# -*- coding: utf-8 -*-
from __future__ import print_function, division
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.autograd import Variable
from torchvision import datasets, transforms
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

import time
import os
from model import two_view_net, two_view_net_vit  # two_view_net_hybrid
from tools.random_erasing import RandomErasing
from tools.autoaugment import ImageNetPolicy
import yaml
from shutil import copyfile
from tools.utils import save_network, setup_seed
from losses.triplet_loss import Tripletloss
from losses.cal_loss import cal_triplet_loss
from triplet_samp_load.Dataloader_University import Dataloader_University, Sampler_University,train_collate_fn
from losses.cross_entroy_loss import cross_entropy_loss
from pytorch_metric_learning import losses, miners

version = torch.__version__
parser = argparse.ArgumentParser(description='Training')
# 本次训练输出的模型的名字
parser.add_argument('--name', default='two_view_street', type=str, help='output model name')
# 训练数据集的地址
parser.add_argument('--data_dir', default='./data/train', type=str, help='training dir path')
# 设置训练时的批次大小
parser.add_argument('--batchsize', default=16, type=int, help='batchsize')
# 训练轮次
parser.add_argument('--num_epochs', default=120, type=int, help='')
# 图像填充大小 默认为10
parser.add_argument('--pad', default=0, type=int, help='padding')
parser.add_argument('--h', default=256, type=int, help='height')
parser.add_argument('--w', default=256, type=int, help='width')

# 随机擦除的概率 默认为0
parser.add_argument('--erasing_p', default=0, type=float, help='Random Erasing probability, in [0,1]')
# 因为没有设置 default 所以只有当添加--color_jitter才调用此方法
parser.add_argument('--color_jitter', action='store_true', help='use color jitter in training')
# 使用颜色数据增强方法
parser.add_argument('--DA', action='store_true', help='use Color Data Augmentation')
# 使用三元组损失的时候 设置每个样本重复采样的次数
parser.add_argument('--sample_num', default=4, type=float, help='num of repeat sampling')
# 三元组 margin
parser.add_argument('--margin', default=0.3, type=float, help='num of margin')

# backbone
parser.add_argument('--backbone', default='Resnet50_ibn', type=str, help='choose backbone VGG16 Resnet50 Resnet101_ibn Resnet50_ibn_mix')
# 是否使用vit
parser.add_argument('--vit', default=0, type=int, help='1表示使用 0表示不使用')
# 是否使用 labelsmooth
parser.add_argument('--labelsmooth', default=0, type=int, help='1表示使用 0表示不使用')
# 网络是否使用共享参数 share默认为TRUE
parser.add_argument('--share', action='store_true', help='share weight between different view')

# 设置 FC层的 drop rate
parser.add_argument('--droprate', default=0.5, type=float, help='drop rate')
# 网络的池化方式 默认为平均池化 可以使用 gem
parser.add_argument('--pool', default='avg+max', type=str, help='pool avg  max avg+max gem')
# 网络最后层下采样的步长 默认为2
parser.add_argument('--stride', default=1, type=int, help='stride')

# 预热的 epoch 个数 默认为 0
parser.add_argument('--warm_epoch', default=5, type=int, help='the first K epoch that needs warm up')
# 初始学习率的大小 默认为 0.01
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
# 学习率突变的 epochs
parser.add_argument('--steps', default=[70, 110], type=int, help='')
# 平衡三元组损失正则化项
parser.add_argument('--balance', default=1.0, type=float, help='balance rate for triplet loss')

# action='store_true' 如果添加 --triplet 就表示使用
parser.add_argument('--triplet', action='store_true', help='use triplet loss')
parser.add_argument('--arcface', action='store_true', help='use ArcFace loss')
parser.add_argument('--circle', action='store_true', help='use Circle loss')
parser.add_argument('--cosface', action='store_true', help='use CosFace loss')
parser.add_argument('--contrast', action='store_true', help='use contrast loss')
parser.add_argument('--lifted', action='store_true', help='use lifted loss')
parser.add_argument('--sphere', action='store_true', help='use sphere loss')
opt = parser.parse_args()

# 根据命令行参数初始化一部分参数
data_dir = opt.data_dir
name = opt.name
vit = opt.vit
balance = opt.balance
labelsmooth = opt.labelsmooth
samp_num = opt.sample_num

# 设置 GPU
torch.cuda.set_device(0)
cudnn.benchmark = True

# 设置随机种子
setup_seed()

# 为训练集添加数据增强方法
transform_train_list = [
    # transforms.RandomResizedCrop(size=(opt.h, opt.w), scale=(0.75,1.0), ratio=(0.75,1.3333), interpolation=3), #Image.BICUBIC)
    transforms.Resize((opt.h, opt.w), interpolation=3),
    transforms.Pad(opt.pad, padding_mode='edge'),
    transforms.RandomCrop((opt.h, opt.w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
]

# 为卫星图像添加数据增强方法 单独添加了旋转90度的放射变换
transform_satellite_list = [
    transforms.Resize((opt.h, opt.w), interpolation=3),
    transforms.Pad(opt.pad, padding_mode='edge'),
    transforms.RandomAffine(90),
    transforms.RandomCrop((opt.h, opt.w)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
]

# 是否添加随机擦除的数据增强方法
if opt.erasing_p > 0:
    transform_train_list = transform_train_list + [RandomErasing(probability=opt.erasing_p, mean=[0.0, 0.0, 0.0])]

# 是否调用 color_jitter 数据颜色增强方法
if opt.color_jitter:
    transform_train_list = [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0)] + transform_train_list
    transform_satellite_list = [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0)] + transform_satellite_list

# 是否使用基于NAS的数据增强方法 auto augmentation 包含对于颜色的增强
if opt.DA:
    transform_train_list = [ImageNetPolicy()] + transform_train_list

# 生成数据增强的字典
data_transforms = {
    'train': transforms.Compose(transform_train_list),
    'satellite': transforms.Compose(transform_satellite_list)
    }

# 生成数据地址 添加数据增强 并生成字典 drone 换成 street
image_datasets = {'satellite': datasets.ImageFolder(os.path.join(data_dir, 'satellite'), data_transforms['satellite']),
                  'street': datasets.ImageFolder(os.path.join(data_dir, 'street'), data_transforms['train'])}

# 获取数据集各个部分的大小并打印
dataset_sizes = {x: len(image_datasets[x])*samp_num for x in ['satellite', 'street']}
print(dataset_sizes)

# 三元组采样
image_datasets_tri = Dataloader_University(opt.data_dir, transforms=data_transforms)
samper = Sampler_University(data_source=image_datasets_tri, batch_size=opt.batchsize, sample_num=opt.sample_num)
dataloaders = torch.utils.data.DataLoader(image_datasets_tri, batch_size=opt.batchsize, sampler=samper, num_workers=4, pin_memory=True, collate_fn=train_collate_fn)

num_classes = len(image_datasets['satellite'].classes)
opt.nclasses = num_classes
print("类别数：", opt.nclasses)


def train_model(model, criterion, optimizer, scheduler, num_epochs=25, vit=0):      # 训练模型

    begin = time.time()

    # warm_up 训练策略设置
    warm_up = 0.1  
    warm_iteration = round(dataset_sizes['satellite'] / opt.batchsize) * opt.warm_epoch  # first 5 epoch
    MAX_LOSS = 10

    if opt.triplet:
        # 域间三元组
        triplet_loss = Tripletloss(margin=opt.margin, balance=balance)
        # 域内三元组
        miner = miners.MultiSimilarityMiner()
        criterion_triplet = losses.TripletMarginLoss(margin=0.3)

    for epoch in range(num_epochs): 
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 20)
        since = time.time()
        model.train(True)
         
        running_cls_loss = 0.0           # 每一个 epoch 将 loss 清零
        running_triplet = 0.0
        running_loss = 0.0
        running_g_loss = 0.0
        running_corrects = 0.0
        running_corrects2 = 0.0

        # 开始小的Iterate
        for data, data2 in dataloaders:

            loss = 0.0
            inputs, labels, _ = data              # 卫星数据
            inputs, labels = Variable(inputs.cuda().detach()), Variable(labels.cuda().detach())
            
            inputs2, labels2, label_id_dr = data2   # 无人机数据
            inputs2, labels2 = Variable(inputs2.cuda().detach()), Variable(labels2.cuda().detach())

            # Graph construction
            _, label1, _ = data
            _, label2, _ = data2
            g_labels = torch.cat((label1, label2), 0)
            one_hot = torch.index_select(torch.eye(num_classes), dim=0, index=g_labels)  # [16, 701]
            # Compute A in Eq. (6)
            adj = torch.mm(one_hot, torch.transpose(one_hot, 0, 1)).float() + torch.eye(g_labels.size()[0]).float()
            w_norm = adj.pow(2).sum(1, keepdim=True).pow(1. / 2)
            adj_norm = adj.div(w_norm)            # normalized adjacency matrix
            adj_norm = Variable(adj_norm.cuda())  # ([16, 16]) bs=8

            now_batch_size, _, _, _ = inputs.shape
            if now_batch_size < opt.batchsize:
                continue
            optimizer.zero_grad()                              # 梯度清零
            if vit == 1:
                outputs, outputs2 = model(inputs, inputs2, label_id_dr)
            else:
                outputs, outputs2, x_g = model(inputs, inputs2, adj_norm)

            logits, ff = outputs                               # 返回概率值和特征
            logits2, ff2 = outputs2

            fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)   # 特征归一化
            fnorm2 = torch.norm(ff2, p=2, dim=1, keepdim=True)        
            ff = ff.div(fnorm.expand_as(ff))                   
            ff2 = ff2.div(fnorm2.expand_as(ff2))

            # Graph attention loss Eq. (9)
            gnorm = torch.norm(x_g, p=2, dim=1, keepdim=True)
            x_g = x_g.div(gnorm.expand_as(x_g))
            g_labels = Variable(g_labels.cuda())
            loss_G = F.nll_loss(x_g, g_labels)

            _, preds = torch.max(logits.data, 1)
            _, preds2 = torch.max(logits2.data, 1)
            cls_loss = criterion(logits, labels) + criterion(logits2, labels2)
            if isinstance(preds, list) and isinstance(preds2,list):
                print("yes")
            if opt.triplet:                                    # 是否使用三元组损失
                f_triplet_loss = cal_triplet_loss(ff,ff2,labels,labels2,triplet_loss)

                # 加上域内的三元组损失  
                hard_pairs = miner(ff, labels)
                # hard_pairs2 = miner(ff2, labels2)           
                f_triplet_loss = criterion_triplet(ff, labels, hard_pairs) + f_triplet_loss  #+ criterion_triplet(ff2, labels2, hard_pairs2)
                
                loss = cls_loss * 0.5 + f_triplet_loss + loss_G*0
            else:
                loss = cls_loss
            
            if epoch < opt.warm_epoch:
                warm_up = min(1.0, warm_up + 0.9 / warm_iteration)
                loss *= warm_up
   
            loss.backward()
            optimizer.step()

            # 记录数据
            if int(version[0]) > 0 or int(version[2]) > 3:  
                running_loss += loss.item() * now_batch_size
            else:  
                running_loss += loss.data[0] * now_batch_size
            
            running_cls_loss += cls_loss * now_batch_size
            running_triplet += f_triplet_loss * now_batch_size
            running_g_loss += loss_G*now_batch_size
            running_corrects += float(torch.sum(preds == labels.data))
            running_corrects2 += float(torch.sum(preds2 == labels2.data))

        scheduler.step()
        epoch_loss = running_loss / dataset_sizes['satellite']      
        epoch_cls_loss = running_cls_loss / dataset_sizes['satellite']
        epoch_triplet_loss = running_triplet / dataset_sizes['satellite']
        epoch_G_loss = running_g_loss / dataset_sizes['satellite']

        epoch_acc = running_corrects / dataset_sizes['satellite']     # epoch 卫星正确率
        epoch_acc2 = running_corrects2 / dataset_sizes['satellite']   # epoch 无人机正确率
        print('Epoch: {}  Loss: {:.4f} Cls_Loss:{:.4f}  Triplet_Loss {:.4f} G_Loss {:.4f} Satellite_Acc: {:.4f}  Drone_Acc: {:.4f}'.format(epoch, epoch_loss, epoch_cls_loss, epoch_triplet_loss, epoch_G_loss, epoch_acc, epoch_acc2))
 
        if epoch_acc > 0.8 and epoch_acc2 > 0.8:
            if epoch_loss < MAX_LOSS and epoch > (num_epochs - 40) or epoch == num_epochs-1:
                MAX_LOSS = epoch_loss   
                save_network(model, opt.name, epoch)
                print(name + " Epoch: " + str(epoch + 1) + " has saved with loss: " + str(epoch_loss))

        time_elapsed = time.time() - since
        print('complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    time_elapsed = time.time() - begin
    print('Total training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    return model


return_feature = opt.arcface or opt.cosface or opt.circle or opt.triplet or opt.contrast or opt.lifted or opt.sphere
print(return_feature)
if vit == 0:   # 是否使用 vit 模型
    model = two_view_net(num_classes, droprate=opt.droprate, stride=opt.stride, pool=opt.pool,
                        share_weight=opt.share, backbone=opt.backbone, circle=return_feature)
   
if vit == 1:
    model = two_view_net_vit(num_classes, droprate=opt.droprate, stride=opt.stride, pool=opt.pool,
                        share_weight=opt.share, backbone=opt.backbone, circle=True)
# else:
#     model = two_view_net_hybrid(num_classes, droprate=opt.droprate, stride=opt.stride, pool=opt.pool,
#                     share_weight=opt.share, backbone=opt.backbone, circle=return_feature)     

ignored_params = list(map(id, model.classifier.parameters()))  # 全连接层和其他的层是不一样的学习率
# ignored_params2 = list(map(id, model.classifier_2.parameters())) 

base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
# base_params = filter(lambda p: id(p) not in ignored_params2, base_params)

optimizer_ft = optim.SGD([
    {'params': base_params, 'lr': 0.1 * opt.lr},  
    {'params': model.classifier.parameters(), 'lr': opt.lr},
    # {'params': model.classifier_2.parameters(), 'lr': opt.lr}

], weight_decay=5e-4, momentum=0.9, nesterov=True)

exp_lr_scheduler = lr_scheduler.MultiStepLR(optimizer_ft, milestones=opt.steps, gamma=0.1)

dir_name = os.path.join('./model', name)  
if not os.path.isdir(dir_name):
    os.mkdir(dir_name)

copyfile('train.py', dir_name + '/train.py')
copyfile('./model.py', dir_name + '/model.py')

with open('%s/opts.yaml' % dir_name, 'w') as fp:      
    yaml.dump(vars(opt), fp, default_flow_style=False)

model = model.cuda()
criterion = nn.CrossEntropyLoss()
if labelsmooth == 1:
    print("use label smooth")
    criterion == cross_entropy_loss()

model = train_model(model, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=opt.num_epochs, vit=opt.vit)  # 调用训练函数

