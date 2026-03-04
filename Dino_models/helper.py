import numpy as np
from Dino_models import aggregators
from Dino_models import backbones
import torch.nn as nn
from torch.autograd import Variable
import torch
from modules.ClassBlock import ClassBlock
from torch.nn import functional as F
from modules.attention import GraphAttentionLayer, SpGraphAttentionLayer


# return backbone models
def get_backbone(
        backbone_arch='dinov2',
        backbone_config={}
):
    if 'resnet50' in backbone_arch.lower():
        return backbones.ResNet(backbone_arch, **backbone_config)

    elif 'dinov2' in backbone_arch.lower():
        return backbones.DINOv2(model_name=backbone_arch, **backbone_config)


# return aggregate layer
def get_aggregator(
        agg_arch='ConvAP',
        agg_config={}
):
    if 'cosplace' in agg_arch.lower():
        assert 'in_dim' in agg_config
        assert 'out_dim' in agg_config
        return aggregators.CosPlace(**agg_config)

    elif 'gem' in agg_arch.lower():
        if agg_config == {}:
            agg_config['p'] = 3
        else:
            assert 'p' in agg_config
        return aggregators.GeMPool(**agg_config)

    elif 'convap' in agg_arch.lower():
        assert 'in_channels' in agg_config
        return aggregators.ConvAP(**agg_config)

    elif 'mixvpr' in agg_arch.lower():
        assert 'in_channels' in agg_config
        assert 'out_channels' in agg_config
        assert 'in_h' in agg_config
        assert 'in_w' in agg_config
        assert 'mix_depth' in agg_config
        return aggregators.MixVPR(**agg_config)

    elif 'salad' in agg_arch.lower():
        assert 'num_channels' in agg_config
        assert 'num_clusters' in agg_config
        assert 'cluster_dim' in agg_config
        assert 'token_dim' in agg_config
        return aggregators.SALAD(**agg_config)

    elif 'afim' in agg_arch.lower():
        assert 'channel' in agg_config
        return aggregators.AFIM(**agg_config)

    elif 'netvlad' in agg_arch.lower():
        assert 'num_clusters' in agg_config
        assert 'dim' in agg_config
        return aggregators.NetVLAD(**agg_config)


class VPRModel(nn.Module):
    def __init__(self,
                 # ---- Backbone
                 backbone_arch='resnet50',
                 backbone_config={},

                 # ---- Aggregator
                 agg_arch='ConvAP',
                 agg_config={},

                 # Linear BN reLU Linear
                 class_num=701,
                 droprate=0.5,
                 circle=True
                 ):
        super(VPRModel, self).__init__()
        # Backbone
        self.encoder_arch = backbone_arch
        self.backbone_config = backbone_config

        # Aggregator
        self.agg_arch = agg_arch
        self.agg_config = agg_config

        # get the backbone and the aggregator
        self.backbone = get_backbone(backbone_arch, backbone_config)
        self.aggregator = get_aggregator(agg_arch, agg_config)

        # classifier
        self.classifier = ClassBlock(768, class_num, droprate, return_f=circle)  # gem=768 l+gem=1024

        # graph
        pool_dim = 768  # 1536
        low_dim = 512
        drop = 0.2
        alpha = 0.2
        nheads = 4
        self.attentions = [SpGraphAttentionLayer(pool_dim, low_dim, dropout=drop, alpha=alpha, concat=True) for _ in
                           range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.out_att = GraphAttentionLayer(low_dim * nheads, class_num, dropout=drop, alpha=alpha, concat=False)
        # self.classifier_2 = ClassBlock(low_dim * nheads, class_num, droprate, return_f=circle)  # gem=768 l+gem=1024

    def forward(self, x1, x2, adj='0', adj_drone='0', s_text='0', d_text='0'):

        if x1 is None:
            y1 = None
        else:
            x1, _ = self.backbone(x1, s_text, is_text=False)
            x1 = self.aggregator(x1)
            # print(x1.shape)
            y1 = self.classifier(x1)
        if x2 is None:
            y2 = None
            dep = None
        else:
            x2, dep = self.backbone(x2, d_text, is_text=False)
            x2 = self.aggregator(x2)
            y2 = self.classifier(x2)  # y1 y2 都包含两部分： 1. 通过第二层FC之后的概率值  2. 中间维度的特征值

        if self.training:
            # cross-modality graph attention
            x = torch.cat((x1, x2), dim=0)  # [16, 1536]
            x_g = F.dropout(x, 0.2, training=self.training)
            x_g = torch.cat([att(x_g, adj) for att in self.attentions], dim=1)
            # x_g = F.dropout(x_g, 0.2, training=self.training)
            x_g = F.elu(self.out_att(x_g, adj))
            x_g = F.log_softmax(x_g, dim=1)

            x_drone = F.dropout(x2, 0.2, training=self.training)
            x_drone = torch.cat([att(x_drone, adj_drone) for att in self.attentions], dim=1)
            # x_drone = F.dropout(x_drone, 0.2, training=self.training)
            x_drone = F.elu(self.out_att(x_drone, adj_drone))
            x_drone = F.log_softmax(x_drone, dim=1)

            # y_drone = self.classifier_2(x_drone)

            # half_size = y1[1].size(0)
            # first_half = x_g_4_fuse[:half_size]
            # second_hale = x_g_4_fuse[half_size:]
            # x_g_4_fuse = first_half + second_hale
            # x_g_4_fuse = self.low_dim(x_g_4_fuse.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)
            #
            # logits, ff = y1
            # logits2, ff2 = y2
            # ff = torch.cat((ff, x_g_4_fuse), dim=1)  # y1[1] torch.Size([8, 512]) torch.Size([16, 2048])
            # ff2 = torch.cat((ff2, x_g_4_fuse), dim=1)
            # y1 = logits, ff
            # y2 = logits2, ff2

            return y1, y2, x_g, x_drone, dep

        else:
            return x1, x2, dep


if __name__ == '__main__':
    model = VPRModel(
        # ---- Encoder
        backbone_arch='dinov2_vitb14',
        backbone_config={
            'num_trainable_blocks': 4,
            'return_token': False,
            'norm_layer': True,
        },
        agg_arch='AFIM',  # NetVLAD
        agg_config={
            # 'num_clusters': 120,
            # 'dim': 1024,
            'channel': 768,  # one branch dim
        },
        class_num=100
    ).eval()

    input_img = Variable(torch.FloatTensor(8, 3, 252, 252))
    adj = torch.randn(16, 16)
    output = model(input_img, input_img, adj)
    print(output[1].shape)
    # print('net output size:', output.shape)
