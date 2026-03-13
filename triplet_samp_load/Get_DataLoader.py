from tools.random_erasing import RandomErasing
from tools.autoaugment import ImageNetPolicy
from torchvision import datasets, transforms
import os
from triplet_samp_load.Dataloader_University import Dataloader_University, Sampler_University, train_collate_fn
from triplet_samp_load.Dataloader_SUSE import Dataloader_SUSE
from triplet_samp_load.Dataloader_CVUSA import Dataloader_CVUSA
import torch

import numpy as np
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from albumentations.core.transforms_interface import ImageOnlyTransform
import imgaug.augmenters as iaa
import copy
from tqdm import tqdm
import time
import random

# ********************************************** apply multi-weather setting for U1652 **********************************************************

class ImgAugTransform(ImageOnlyTransform):
    def __init__(self, aug, always_apply=False, p=1.0):
        super(ImgAugTransform, self).__init__(always_apply, p)
        self.aug = aug

    def apply(self, img, **params):
        return self.aug(image=img)


# 自定义云层变换
class CustomCloudLayer(ImgAugTransform):
    def __init__(self, intensity_mean=225, intensity_freq_exponent=-2, intensity_coarse_scale=2,
                 alpha_min=1.0, alpha_multiplier=0.9, alpha_size_px_max=10, alpha_freq_exponent=-2,
                 sparsity=0.9, density_multiplier=0.5, seed=35, always_apply=True, p=1.0):
        aug = iaa.CloudLayer(
            intensity_mean=intensity_mean,
            intensity_freq_exponent=intensity_freq_exponent,
            intensity_coarse_scale=intensity_coarse_scale,
            alpha_min=alpha_min,
            alpha_multiplier=alpha_multiplier,
            alpha_size_px_max=alpha_size_px_max,
            alpha_freq_exponent=alpha_freq_exponent,
            sparsity=sparsity,
            density_multiplier=density_multiplier,
            seed=seed
        )
        super(CustomCloudLayer, self).__init__(aug, always_apply, p)


# 自定义雨变换
class CustomRain(ImgAugTransform):
    def __init__(self, drop_size=(0.05, 0.1), speed=(0.04, 0.06), seed=None, always_apply=True, p=1.0):
        aug = iaa.Rain(
            drop_size=drop_size,
            speed=speed,
            seed=seed
        )
        super(CustomRain, self).__init__(aug, always_apply, p)


# 自定义雪花变换
class CustomSnowflakes(ImgAugTransform):
    def __init__(self, flake_size=(0.5, 0.8), speed=(0.007, 0.03), seed=None, always_apply=True, p=1.0):
        aug = iaa.Snowflakes(
            flake_size=flake_size,
            speed=speed,
            seed=seed
        )
        super(CustomSnowflakes, self).__init__(aug, always_apply, p)


iaa_weather_list = [

    # 0. Normal
    A.NoOp(),
    # 1. Fog
    A.Compose([
        CustomCloudLayer()
    ]),
    # 2. Rain
    A.Compose([
        CustomRain(drop_size=(0.05, 0.1), speed=(0.04, 0.06), seed=38),
        CustomRain(drop_size=(0.05, 0.1), speed=(0.04, 0.06), seed=35),
        CustomRain(drop_size=(0.1, 0.2), speed=(0.04, 0.06), seed=73),
        CustomRain(drop_size=(0.1, 0.2), speed=(0.04, 0.06), seed=93),
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=95),
    ]),
    # 3. Snow
    A.Compose([
        CustomSnowflakes(flake_size=(0.5, 0.8), speed=(0.007, 0.03), seed=38),
        CustomSnowflakes(flake_size=(0.5, 0.8), speed=(0.007, 0.03), seed=35),
        CustomSnowflakes(flake_size=(0.6, 0.9), speed=(0.007, 0.03), seed=74),
        CustomSnowflakes(flake_size=(0.6, 0.9), speed=(0.007, 0.03), seed=94),
        CustomSnowflakes(flake_size=(0.5, 0.9), speed=(0.007, 0.03), seed=96),
    ]),
    # 4. Fog+Rain
    A.Compose([
        CustomCloudLayer(),
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=35),
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=36)
    ]),
    # 5. Fog+Snow
    A.Compose([
        CustomCloudLayer(),
        CustomSnowflakes(flake_size=(0.5, 0.9), speed=(0.007, 0.03), seed=35),
        CustomSnowflakes(flake_size=(0.5, 0.9), speed=(0.007, 0.03), seed=36)
    ]),
    # 6. Rain+Snow
    A.Compose([
        CustomSnowflakes(flake_size=(0.5, 0.8), speed=(0.007, 0.03), seed=35),
        CustomRain(drop_size=(0.05, 0.1), speed=(0.04, 0.06), seed=35),
        CustomRain(drop_size=(0.1, 0.2), speed=(0.04, 0.06), seed=92),
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=91),
        CustomSnowflakes(flake_size=(0.6, 0.9), speed=(0.007, 0.03), seed=74),
    ]),
    # 7. Dark
    A.Compose([
        A.OneOf([
            A.GaussianBlur(blur_limit=(9, 11), p=0.5),
            A.MultiplicativeNoise(multiplier=[0.5, 1.5], per_channel=True, p=0.5),
        ]),
        A.RandomBrightnessContrast(brightness_limit=(-0.3, -0.15), contrast_limit=(0.2, 0.2), p=1)
    ]),
    # 8. Over-exposure
    A.Compose([
        A.RandomBrightnessContrast(brightness_limit=(0, 0.3), contrast_limit=(1.3, 1.6), p=1)
    ]),
    # 9. Wind
    A.Compose([
        A.MotionBlur(blur_limit=15, p=1)
    ])
]


def get_data_loader(h, w, pad, erasing_p, color_jitter, DA, data_dir, sample_num, batchsize, data_name):

    transform_train_list = [
        transforms.Resize((h, w), interpolation=3),
        # multiweather
        transforms.Pad(pad, padding_mode='edge'),
        transforms.RandomCrop((h, w)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    street_transform_train_list = [  # 112 616
        transforms.Resize((112, 616), interpolation=3),
        transforms.Pad(pad, padding_mode='edge'),
        transforms.RandomCrop((112, 616)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    transform_satellite_list = [
        transforms.Resize((h, w), interpolation=3),
        transforms.Pad(pad, padding_mode='edge'),
        transforms.RandomAffine(90),
        transforms.RandomCrop((h, w)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    transform_depth_list = A.Compose([A.Resize(32, 32, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
                                        ToTensorV2(),
                                    ])

    # 是否添加随机擦除的数据增强方法
    if erasing_p > 0:
        transform_train_list = transform_train_list + [RandomErasing(probability=erasing_p, mean=[0.0, 0.0, 0.0])]

    # 是否调用 color_jitter 数据颜色增强方法
    if color_jitter:
        transform_train_list = [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1,
                                                       hue=0)] + transform_train_list
        transform_satellite_list = [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1,
                                                           hue=0)] + transform_satellite_list

    # 是否使用基于NAS的数据增强方法 auto augmentation 包含对于颜色的增强
    if DA:
        transform_train_list = [ImageNetPolicy()] + transform_train_list

    # 生成数据增强的字典
    data_transforms = {
        'train': transforms.Compose(transform_train_list),
        'satellite': transforms.Compose(transform_satellite_list),
        'street': transforms.Compose(street_transform_train_list),
        'depth': transform_depth_list
    }

    # 生成数据地址 添加数据增强 并生成字典 drone 换成 street
    if data_name == 'SUSE':
        image_datasets = {
            'satellite': datasets.ImageFolder(os.path.join(data_dir, '150', 'satellite'), data_transforms['satellite']),
        }
    elif data_name == 'University_1652':
        image_datasets = {
            'satellite': datasets.ImageFolder(os.path.join(data_dir, 'satellite'), data_transforms['satellite']),
        }
    elif data_name == 'CVUSA':
        image_datasets = {
            'satellite': datasets.ImageFolder(os.path.join(data_dir, 'satellite'), data_transforms['satellite']),
        }

    # 获取数据集各个部分的大小并打印
    dataset_sizes = len(image_datasets['satellite']) * sample_num

    # choose dataset
    if data_name == 'University_1652':
        image_datasets_tri = Dataloader_University(data_dir, transforms=data_transforms)

    elif data_name == 'SUSE':
        image_datasets_tri = Dataloader_SUSE(data_dir, transforms=data_transforms)

    elif data_name == 'CVUSA':
        image_datasets_tri = Dataloader_CVUSA(data_dir, transforms=data_transforms)


    # 三元组采样
    samper = Sampler_University(data_source=image_datasets_tri, batch_size=batchsize, sample_num=sample_num)
    dataloaders = torch.utils.data.DataLoader(image_datasets_tri, batch_size=batchsize, sampler=samper,
                                              num_workers=0,
                                              pin_memory=True, collate_fn=train_collate_fn)

    num_classes = len(image_datasets['satellite'].classes)
    return dataloaders, num_classes, dataset_sizes

