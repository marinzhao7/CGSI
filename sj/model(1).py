import torch
import torch.nn as nn
from torch.nn import init
from torchvision import models
from torch.autograd import Variable
from torch.nn import functional as F
from modules.resnet_ibn import resnet50_ibn_a, resnet101_ibn_a
from tools.mix_style import MixStyle
from modules.vit_pytorch import vit_small_patch16_224_TransReID
# from modules.TFC import TFC
from modules.Adaptive_Feature_Integration_Module import AFIM as CWAM
from modules.resnet import ResNet, BasicBlock
from modules.attention import GraphAttentionLayer

# GeM pooling
class GeM(nn.Module):
    def __init__(self, dim=2048, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(dim) * p, requires_grad=True)  # initial p
        self.eps = eps
        self.dim = dim

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

    def gem(self, x, p=3, eps=1e-6):
        x = torch.transpose(x, 1, -1)
        x = x.clamp(min=eps).pow(p)
        x = torch.transpose(x, 1, -1)
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))
        x = x.view(x.size(0), x.size(1))
        x = x.pow(1. / p)
        return x

    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(
            self.eps) + ',' + 'dim=' + str(self.dim) + ')'


# 凯明初始化
def weights_init_kaiming(m):
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')  # For old pytorch, you may use kaiming_normal.
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


# 对分类层初始化
def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, std=0.001)
        init.constant_(m.bias.data, 0.0)


# 当inplace=True时： 就是将从上层网络 nn.Conv2d 中传递下来的 tensor 直接进行修改，这样能够节省运算内存，不用多存储其他变量
def fix_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True


# in_dim --> 512 BN Drop 512-->701
class ClassBlock(nn.Module):  # 全连接层 BN层 relu 全连接层
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=512, linear=True,
                 return_f=True):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        # 添加线性层
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim

        # 添加BN层
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]

        # 添加 ReLU
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate > 0:
            add_block += [nn.Dropout(p=droprate)]

        # 将以上层组织到 Sequential 中并进行初始化
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        # 初始化分类层
        classifier = []
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)

        self.add_block = add_block
        self.classifier = classifier

    def forward(self, x):
        x = self.add_block(x)
        # 判断是否需要返回feature
        if self.return_f:
            # 预留没有经过最后分类层的 feature
            f = x
            x = self.classifier(x)
            return x, f
        else:
            x = self.classifier(x)
            return x


# VGG16 为 backbone
class ft_net_VGG16(nn.Module):

    def __init__(self, stride=2, init_model=None, pool='avg'):
        super(ft_net_VGG16, self).__init__()
        model_ft = models.vgg16_bn(pretrained=True)
        # if stride == 1:
        #     model_ft.layer4[0].downsample[0].stride = (1, 1)
        #     model_ft.layer4[0].conv2.stride = (1, 1)
        self.pool = pool

        if pool == 'avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))

        elif pool == 'avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))

        elif pool == 'max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))

        elif pool == 'gem':
            model_ft.gem2 = GeM(dim=512)

        self.model = model_ft

        if init_model is not None:
            self.model = init_model.model
            self.pool = init_model.pool

    def forward(self, x):
        x = self.model.features(x)
        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)

        x = x.view(x.size(0), x.size(1))
        return x


# Define the mix-based Model
class ft_net_mix(nn.Module):
    def __init__(self, stride=2, init_model=None, pool='avg'):
        super(ft_net_mix, self).__init__()
        model_ft = resnet50_ibn_a(last_stride=stride, pretrained=False)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)

        self.mixstyle = MixStyle()

        self.pool = pool
        if pool == 'avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
        elif pool == 'max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'gem':
            model_ft.gem2 = GeM(dim=2048)

        self.model = model_ft

        if init_model is not None:
            self.model = init_model.model
            self.pool = init_model.pool

    def forward(self, x, x2):
        # x = torch.cat((x, x2), dim=0)
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)

        x2 = self.model.conv1(x2)
        x2 = self.model.bn1(x2)
        x2 = self.model.relu(x2)
        x2 = self.model.maxpool(x2)
        x2 = self.model.layer1(x2)

        # 加一层 mixstyle
        x = self.mixstyle(x, x2)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)  # torch.Size([16, 2048, 8, 8])

        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)  # torch.Size([16, 2048, 1, 1])

        x = x.view(x.size(0), x.size(1))  # torch.Size([16, 2048])
        return x


# Define the ResNet50_ibn_a backbone
# class ft_net_ibn(nn.Module):
#     def __init__(self, stride=2, pool='avg'):
#         super(ft_net_ibn, self).__init__()
#         model_ft_ibn = resnet50_ibn_a(last_stride=stride, pretrained=False)  # 这里在定义模型时直接去掉了全连接层
#         model_ft_ibn.load_param('pre_weights/resnet50_ibn_a.pth.tar')
#         self.pool = pool
#         self.afim = AFIM()
#         # self.multihead_attention = nn.MultiheadAttention(embed_dim=2048, num_heads=16)
#
#         # 选择池化的方式  是否应该有更好的方法自动判断选择怎样的池化方式 ？？？
#         if pool == 'avg+max':
#             model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
#             model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
#         elif pool == 'avg':
#             model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
#         elif pool == 'max':
#             model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
#         elif pool == 'gem':
#             model_ft_ibn.gem2 = GeM(dim=2048)
#         self.model = model_ft_ibn
#
#     def forward(self, x):
#         x = self.model(x)  # ([16, 2048, 8, 8])
#
#         """
#         # 添加多头注意力
#         b, c, h, w = x.size()
#         x = x.flatten(2).permute(2, 0, 1)
#         x, _ = self.multihead_attention(x, x, x)
#         x = x.permute(1, 2, 0).view(b, c, h, w)
#         """
#
#         # 如果选择 'avg+max' 则选择使用 AFIM 模块
#         if self.pool == 'avg+max':
#             x = self.afim(x)
#         elif self.pool == 'avg':
#             x = self.model.avgpool2(x)
#         elif self.pool == 'max':
#             x = self.model.maxpool2(x)
#         elif self.pool == 'gem':
#             x = self.model.gem2(x)  # torch.Size([16, 2048, 1, 1])
#         x = x.view(x.size(0), x.size(1))  # torch.Size([16, 2048])
#         return x


class ft_net_ibn(nn.Module):
    def __init__(self, stride=2, pool='avg'):
        super(ft_net_ibn, self).__init__()
        model_ft_ibn = resnet50_ibn_a(last_stride=stride, pretrained=False)
        model_ft_ibn.load_param('pre_weights/resnet50_ibn_a.pth.tar')
        self.pool = pool
        self.cwam = CWAM()
        self.multihead_attention = nn.MultiheadAttention(embed_dim=2048, num_heads=16)
        if pool =='avg+max':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
            #self.classifier = ClassBlock(4096, class_num, droprate)
        elif pool=='avg':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            #self.classifier = ClassBlock(2048, class_num, droprate)
        elif pool=='max':
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
        elif pool=='gem':
            model_ft_ibn.gem2 = GeM(dim=2048)
        self.model = model_ft_ibn

    def forward(self, x):
        x = self.model(x)              # ([16, 2048, 8, 8])
        # 添加多头注意力
        # b,c,h,w = x.size()
        # x = x.flatten(2).permute(2,0,1)
        # x, _ = self.multihead_attention(x,x,x)
        # x = x.permute(1,2,0).view(b,c,h,w)
        # print(x.shape)
        #
        if self.pool == 'avg+max':
            # x1 = self.model.avgpool2(x)
            # x2 = self.model.maxpool2(x)
            # # 在特征聚合处进行修改
            # x = torch.cat((x1,x2), dim = 1)
            # print(x.shape)

            x = self.cwam(x)
            # print(x.shape)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)       # torch.Size([16, 2048, 1, 1])
        x = x.view(x.size(0), x.size(1)) # torch.Size([16, 2048])

        return x




# 混合模型
class ft_net_ibn_hybrid(nn.Module):
    def __init__(self, stride=2, pool='avg'):
        super(ft_net_ibn_hybrid, self).__init__()
        model_ft_ibn = resnet50_ibn_a(last_stride=stride, pretrained=False)
        model_ft_ibn.load_param('pre_weights/resnet50_ibn_a.pth.tar')
        self.pool = pool
        # 调用 Transformer 模型
        self.TFC = TFC(h=16, w=16, in_channel=2048, out_channel=2048, num_patch=256, p_size=1, emb_dropout=0.1,
                       T_depth=1, heads=16, dim_head=64, mlp_dim=2048, dropout=0.1).cuda()

        if pool == 'avg+max':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'avg':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
        elif pool == 'max':
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'gem':
            model_ft_ibn.gem2 = GeM(dim=2048)
        self.model = model_ft_ibn

    def forward(self, x):
        x = self.model(x)  # ([16, 2048, 8, 8])

        # 在得到CNN特征之后使用 transformer 应该不太合适 ？？？ 可以参考 mix 模型那里  在浅层或者中间层添加
        x, x_ = self.TFC(x)

        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)  # torch.Size([16, 2048, 1, 1])
        x = x.view(x.size(0), x.size(1))  # torch.Size([16, 2048])
        return x


# ResNet101_ibn_a
class ft_net_ibn_101(nn.Module):
    def __init__(self, stride=2, pool='avg'):
        super(ft_net_ibn_101, self).__init__()
        model_ft_ibn = resnet101_ibn_a(last_stride=stride, pretrained=False)
        model_ft_ibn.load_param('pre_weights/resnet50_ibn_a.pth.tar')
        self.pool = pool
        if pool == 'avg+max':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'avg':
            model_ft_ibn.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
        elif pool == 'max':
            model_ft_ibn.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'gem':
            model_ft_ibn.gem2 = GeM(dim=2048)
        self.model = model_ft_ibn

    def forward(self, x):
        x = self.model(x)
        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)  # torch.Size([16, 2048, 1, 1])
        x = x.view(x.size(0), x.size(1))  # torch.Size([16, 2048])
        return x


# ResNet50-based Model
class ft_net(nn.Module):
    def __init__(self, stride=2, pool='avg'):
        super(ft_net, self).__init__()
        # model_ft = models.resnet101(pretrained=True)
        model_ft = ResNet(last_stride=stride, block=BasicBlock, layers=[2, 2, 2, 2])
        model_ft.load_param('/home/sun/.cache/torch/hub/checkpoints/resnet18-5c106cde.pth')

        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1, 1)
            model_ft.layer4[0].conv2.stride = (1, 1)

        self.pool = pool
        if pool == 'avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
        elif pool == 'max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))
        elif pool == 'gem':
            model_ft.gem2 = GeM(dim=2048)

        self.model = model_ft

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)  # torch.Size([16, 2048, 8, 8])

        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1, x2), dim=1)
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
        elif self.pool == 'gem':
            x = self.model.gem2(x)  # torch.Size([16, 2048, 1, 1])
        x = x.view(x.size(0), x.size(1))  # torch.Size([16, 2048])
        return x


# 将backbone整合 组成整体的网络 并选择是否权重共享
class two_view_net(nn.Module):
    def __init__(self, class_num, droprate, stride=2, pool='avg', share_weight=True, backbone='VGG16', circle=False):
        super(two_view_net, self).__init__()
        self.backbone = backbone

        if backbone == 'VGG16':
            self.model_1 = ft_net_VGG16(stride=stride, pool=pool)
        if backbone == 'Resnet50':
            self.model_1 = ft_net(stride=stride, pool=pool)
        if backbone == 'Resnet50_ibn':
            self.model_1 = ft_net_ibn(stride=stride, pool=pool)
        if backbone == 'Resnet101_ibn':
            self.model_1 = ft_net_ibn_101(stride=stride, pool=pool)
        if backbone == 'Resnet50_ibn_mix':
            self.model_1 = ft_net_mix(stride=stride, pool=pool)
        # 判断是否使用混合网络
        if backbone == 'Hybrid':
            self.model_1 = ft_net_ibn_hybrid(stride=stride, pool=pool)

        # 如果是共享权重的话 就只初始化一次
        if share_weight:
            self.model_2 = self.model_1
        else:
            if backbone == 'VGG16':
                self.model_2 = ft_net_VGG16(stride=stride, pool=pool)
            if backbone == 'Resnet50':
                self.model_2 = ft_net(stride=stride, pool=pool)
            if backbone == 'Resnet50_ibn':
                self.model_2 = ft_net_ibn(stride=stride, pool=pool)
            if backbone == 'Resnet101_ibn':
                self.model_2 = ft_net_ibn_101(stride=stride, pool=pool)
            if backbone == 'Resnet50_ibn_mix':
                self.model_2 = ft_net_mix(stride=stride, pool=pool)

        self.circle = circle
        if backbone == 'Resnet50' or 'Resnet50_ibn' or 'Resnet101_ibn' or 'Resnet50_ibn_mix':
            if pool == 'avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate, return_f=circle)
            else:
                self.classifier = ClassBlock(2048, class_num, droprate, return_f=circle)

        if backbone == 'VGG16':
            if pool == 'avg+max':
                self.classifier = ClassBlock(1024, class_num, droprate, return_f=circle)
            else:
                self.classifier = ClassBlock(512, class_num, droprate, return_f=circle)
        pool_dim = 4096
        low_dim = 1024
        drop = 0.2
        alpha = 0.2
        nheads = 4
        self.attentions = [GraphAttentionLayer(pool_dim, low_dim, dropout=drop, alpha=alpha, concat=True) for _ in
                           range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.out_att = GraphAttentionLayer(low_dim * nheads, class_num, dropout=drop, alpha=alpha, concat=False)

    def forward(self, x1, x2, adj):
        # 根据是否输入数据选择不同分支的模型 不过如果是共享权重的话 model_1 model_2 都是一样的 判断也就没有必要了
        if x1 is None:
            y1 = None
        else:
            x1 = self.model_1(x1)
            y1 = self.classifier(x1)

        if x2 is None:
            y2 = None
        else:
            x2 = self.model_2(x2)     # x1 x2 为模型的输出 还没经过全连接层
            y2 = self.classifier(x2)  # y1 y2 都包含两部分： 1. 通过第二层FC之后的概率值  2. 中间维度的特征值
        if self.training:

            # cross-modality graph attention
            x = torch.cat((x1, x2), dim=0)  # [16, 2048]
            x_g = F.dropout(x, 0.2, training=self.training)
            x_g = torch.cat([att(x_g, adj) for att in self.attentions], dim=1)
            x_g = F.dropout(x_g, 0.2, training=self.training)
            x_g = F.elu(self.out_att(x_g, adj))
            x_g = F.log_softmax(x_g, dim=1)
            return y1, y2, x_g  # x1, x2  # 原始代码没有判断 self.training 直接 return y1, y2
        else:
            return x1, x2
        # return  x1, x2#x1, x2 # y1, y2 #


# 思路可以有  最后的返回值 以及 单独对 drone进行网络处理的部分  注意模型默认是 share weight 的
class two_view_net_vit(nn.Module):
    def __init__(self, class_num, droprate, stride=2, pool='avg', share_weight=True, backbone='VGG16', circle=False, ):
        super(two_view_net_vit, self).__init__()
        self.backbone = backbone
        self.model_path = "/home/sun/store/UAV/University1652-Baseline-5.29/pre_weights/vit_small_p16_224-15ec54c9.pth"
        if backbone == 'VGG16':
            self.model_1 = ft_net_VGG16(stride=stride, pool=pool)
        if backbone == 'Resnet50':
            self.model_1 = ft_net(stride=stride, pool=pool)
        if backbone == 'Resnet50_ibn':
            self.model_1 = ft_net_ibn(stride=stride, pool=pool)
        if backbone == 'Resnet101_ibn':
            self.model_1 = ft_net_ibn_101(stride=stride, pool=pool)
        if backbone == 'Resnet50_ibn_mix':
            self.model_1 = ft_net_mix(stride=stride, pool=pool)

        # 无人机添加高度和角度信息 额外的 Transformer 分支
        self.model_dr = vit_small_patch16_224_TransReID(camera=3, view=18)
        self.model_dr.load_param(self.model_path)

        if share_weight:
            self.model_2 = self.model_1
        else:
            if backbone == 'VGG16':
                self.model_2 = ft_net_VGG16(stride=stride, pool=pool)
            if backbone == 'Resnet50':
                self.model_2 = ft_net(stride=stride, pool=pool)
            if backbone == 'Resnet50_ibn':
                self.model_2 = ft_net_ibn(stride=stride, pool=pool)
            if backbone == 'Resnet101_ibn':
                self.model_2 = ft_net_ibn_101(stride=stride, pool=pool)
            if backbone == 'Resnet50_ibn_mix':
                self.model_2 = ft_net_mix(stride=stride, pool=pool)

        self.circle = circle
        if backbone == 'Resnet50' or 'Resnet50_ibn' or 'Resnet101_ibn' or 'Resnet50_ibn_mix':
            if pool == 'avg+max':
                self.classifier_1 = ClassBlock(4096, class_num, droprate, return_f=circle)
                self.classifier_2 = ClassBlock(4096 + 768, class_num, droprate, return_f=circle)

            else:
                self.classifier = ClassBlock(2048, class_num, droprate, return_f=circle)

        if backbone == 'VGG16':
            if pool == 'avg+max':
                self.classifier = ClassBlock(1024 + 768, class_num, droprate, return_f=circle)
            else:
                self.classifier = ClassBlock(512 + 768, class_num, droprate, return_f=circle)

    def forward(self, x1, x2, id_num_dr):
        if x1 is None:
            y1 = None
            x1_in = None
        else:
            x1_in = self.model_1(x1)
            y1 = self.classifier_1(x1_in)
            print(y1[1].shape)
        if x2 is None:
            y2 = None
            f_dr = None
        else:
            x2_in = self.model_2(x2)
            x_dr = self.model_dr(x2, id_num_dr)
            f_dr = torch.cat((x2_in, x_dr), dim=1)
            y2 = self.classifier_2(f_dr)

        return x1_in, f_dr  # y1, y2 #, y3 , y4


if __name__ == '__main__':
    net = two_view_net_vit(701, droprate=0.5, backbone='Resnet50_ibn')
    input = Variable(torch.FloatTensor(16, 3, 256, 256))
    output1, output2 = net(input, input)
    print('net output size:')

    net = two_view_net_vit(701, droprate=0.5, backbone='Resnet50_ibn')
    input = Variable(torch.FloatTensor(16, 3, 256, 256))
    output1, output2 = net(input, input)
    print('net output size:', output2[1].shape)
