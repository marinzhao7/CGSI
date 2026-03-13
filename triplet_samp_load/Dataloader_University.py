import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import os
import numpy as np
from PIL import Image
import glob

import numpy as np
import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform
import imgaug.augmenters as iaa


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
    ]),
    # 10. Over-exposure+Rain
    A.Compose([
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=35),
        CustomRain(drop_size=(0.05, 0.2), speed=(0.04, 0.06), seed=36),
        A.RandomBrightnessContrast(brightness_limit=(0, 0.3), contrast_limit=(1.3, 1.6), p=1)
    ])
]

depth_root = '/data/zhaorui/Datasets/University-Release/depth/train/depth'

train_weather_transforms = A.OneOf(iaa_weather_list, p=1.0)

class Multimodel_Dateset_suse(torch.utils.data.Dataset):
    def __init__(self, data_path, transform):
        self.transforms = transform
        self.img_data_path = data_path

        if "drone" in os.path.basename(self.img_data_path):
            self.text_path = os.path.join(os.path.dirname(data_path), "text_drone")
            self.drone_tensor = torch.load(os.path.join(self.text_path, "drone.pth"))
        elif "satellite" in os.path.basename(self.img_data_path):
            self.text_path = os.path.join(os.path.dirname(data_path), "text_satellite")
            self.satellite_tensor = torch.load(os.path.join(self.text_path, "satellite.pth"))

        img_list = glob.glob(os.path.join(data_path, "*"))
        # print(img_list)
        self.classes = os.listdir(data_path)
        self.img_names = []
        for imgs in img_list:
            self.img_names += glob.glob(os.path.join(imgs, '*'))
            len_img = len(glob.glob(os.path.join(imgs, '*')))
        self.labels = range(len(img_list))
        img_arr = np.array(self.labels).reshape(1, -1)
        img_arr = np.repeat(img_arr, len_img).tolist()

        self.imgs = list(zip(self.img_names, img_arr))
        # print(imgs[:10])
        # for img_dir in img_list:
        #     for img_file in glob.glob(os.path.join(img_dir, "*")):

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, item):
        img = self.img_names[item]
        # text = self.text[os.path.basename(self.img_names[item])]
        if "drone" in os.path.basename(self.img_data_path):
            # name = os.path.basename(img).split('.')[0] + '.pth'
            text = self.drone_tensor.cpu()
        elif "satellite" in os.path.basename(self.img_data_path):
            text = self.satellite_tensor.cpu()
        label = self.labels[self.classes.index(os.path.basename(os.path.dirname(img)))]

        text_pth = img

        img = Image.open(img).convert('RGB')
        img = self.transforms(img)
        # return img, text, label
        return img, text_pth, label


class Multimodel_Dateset(torch.utils.data.Dataset):
    def __init__(self, data_path, transforms, weather_id=0):
        self.weather_id = weather_id
        self.transforms = transforms
        self.img_data_path = data_path

        # if "drone" in os.path.basename(self.img_data_path):
        #     self.text_path = os.path.join(os.path.dirname(data_path), "text_drone")
        # elif "satellite" in os.path.basename(self.img_data_path):
        #     self.text_path = os.path.join(os.path.dirname(data_path), "text_satellite")
        #     self.tensor = torch.load(os.path.join(self.text_path, "satellite.pth"))

        img_list = glob.glob(os.path.join(data_path, "*"))
        self.classes = os.listdir(data_path)
        self.img_names = []
        for imgs in img_list:
            self.img_names += glob.glob(os.path.join(imgs, '*'))
            len_img = len(glob.glob(os.path.join(imgs, '*')))
        self.labels = range(len(img_list))
        img_arr = np.array(self.labels).reshape(1, -1)
        img_arr = np.repeat(img_arr, len_img).tolist()

        self.imgs = list(zip(self.img_names, img_arr))
        # print(imgs[:10])
        # for img_dir in img_list:
        #     for img_file in glob.glob(os.path.join(img_dir, "*")):

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, item):
        img = self.img_names[item]
        # text = self.text[os.path.basename(self.img_names[item])]
        # if "drone" in os.path.basename(self.img_data_path):
        #     name = os.path.basename(img).split('.')[0] + '.pth'
        #     text = torch.load(os.path.join(self.text_path, name)).cpu()
        # elif "satellite" in os.path.basename(self.img_data_path):
        #     text = self.tensor.cpu()
        # print(text.device)
        text = '0'
        label = self.labels[self.classes.index(os.path.basename(os.path.dirname(img)))]
        # print(img, label)
        img = Image.open(img).convert('RGB')
        img = iaa_weather_list[self.weather_id](image=np.array(img))['image']
        img = self.transforms(Image.fromarray(img))
        return img, text, label


class Dataloader_University(Dataset):
    def __init__(self, root, transforms, names=['satellite', 'drone']):
        super(Dataloader_University).__init__()

        # if "drone" in os.path.basename(self.img_data_path):
        #     self.text_path = os.path.join(os.path.dirname(root), "text_drone")
        # elif "satellite" in os.path.basename(self.img_data_path):
        #     self.text_path = os.path.join(os.path.dirname(root), "text_satellite")
        #     self.tensor = torch.load(os.path.join(self.text_path, "satellite.pth"))

        self.transforms_drone_street = transforms['train']  # 加载数据增强操作
        self.transforms_satellite = transforms['satellite']
        self.transform_depth = transforms['depth']
        self.root = root
        self.names = names

        dict_path = {}  # 存放 satellite图片绝对路径的list + drone图片绝对路径的list
        for name in names:  # 依次遍历 names=['satellite', 'drone']
            dict_ = {}
            for cls_name in os.listdir(os.path.join(root, name)):  # cls_name 表示的是图片的类别 一个类别文件夹里面存放着drone或sate图像
                img_list = os.listdir(os.path.join(root, name, cls_name))  # 图片的名字 1006.jpg
                img_path_list = [os.path.join(root, name, cls_name, img) for img in img_list]  # 一个类别的所有图像绝对地址
                dict_[cls_name] = img_path_list
            dict_path[name] = dict_

        # 获取设置名字与索引之间的镜像
        cls_names = os.listdir(os.path.join(root, names[0]))  # 根据 satellite 中的类别获取类别名
        cls_names.sort()  # 将类别名由小到大排序
        map_dict = {i: cls_names[i] for i in range(len(cls_names))}  # {0:'0839', 1:'0842', ...}

        self.cls_names = cls_names
        self.map_dict = map_dict
        self.dict_path = dict_path
        self.index_cls_nums = 2

    # 从指定的视角+类别中随机抽一张出来 返回PIL读取的图像和类别（1354）
    def sample_from_cls(self, name, cls_num):
        img_path = self.dict_path[name][cls_num]
        img_path = np.random.choice(img_path, 1)[0]
        img = Image.open(img_path).convert("RGB")
        if name == 'drone':
            dep = os.path.join(depth_root, img_path.split('/')[-2], img_path.split('/')[-1].replace('.jpeg', '.pt'))
            return img, img_path, dep
        return img, img_path

    def __getitem__(self, index):
        cls_nums = self.map_dict[index]

        img, img_path = self.sample_from_cls("satellite", cls_nums)
        img_s = self.transforms_satellite(img)
        # sate_p = img_path.split('satellite')[0]
        # sate_p = os.path.join(sate_p, "text_satellite", "satellite.pth")
        # sate_pth = torch.load(sate_p).cpu()
        sate_pth = img_path

        img, img_path, dep  = self.sample_from_cls("drone", cls_nums)
        img_d = train_weather_transforms(image=np.array(img))['image']
        img_d = self.transforms_drone_street(Image.fromarray(img_d))

        depth = np.array(torch.load(dep))
        dep_map = self.transform_depth(image=depth)['image']


        # name = os.path.basename(img_path).split('.')[0] + '.pth'
        # drone_p = img_path.split('drone')[0]
        # drone_p = os.path.join(drone_p, "text_drone", name)
        # drone_pth = torch.load(drone_p).cpu()
        drone_pth = img_path

        return img_s, img_d, index, sate_pth, drone_pth, dep_map  # 卫星图 无人机图 类别索引（也就是训练标签）第四项没有用

    def __len__(self):
        return len(self.cls_names)  # 返回类别len


class Sampler_University(object):  # 选取一个batch的图片 并设置每个样本采样的个数

    def __init__(self, data_source, batch_size=8, sample_num=4):
        self.data_len = len(data_source)
        self.batchsize = batch_size
        self.sample_num = sample_num
        self.data_source = data_source

    def __iter__(self):
        data_list = np.arange(0, self.data_len)
        np.random.shuffle(data_list)
        nums = np.repeat(data_list, self.sample_num, axis=0)
        return iter(nums)

    def __len__(self):
        return len(self.data_source)


# collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
def train_collate_fn(batch):
    img_s, img_d, ids, sate_pth, drone_pth, dep_map = zip(*batch)
    ids = torch.tensor(ids, dtype=torch.int64)
    # sate_pth = torch.stack(sate_pth)
    # drone_pth = torch.stack(drone_pth)
    # sate_pth = torch.tensor([item.cpu().detach().numpy() for item in sate_pth]).cuda()
    # drone_pth = torch.tensor([item.cpu().detach().numpy() for item in drone_pth]).cuda()

    return [torch.stack(img_s, dim=0), ids, sate_pth], [torch.stack(img_d, dim=0), ids, drone_pth, torch.stack(dep_map, dim=0)]


if __name__ == '__main__':
    transform_train_list = [
        transforms.Resize((256, 256), interpolation=3),
        transforms.Pad(10, padding_mode='edge'),
        transforms.RandomCrop((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    transform_train_list = {"satellite": transforms.Compose(transform_train_list),
                            "train": transforms.Compose(transform_train_list),
                            'depth': transforms.Compose([transforms.Resize((256, 256), interpolation=3), transforms.ToTensor()])}
    datasets = Dataloader_University(root="/data/zhaorui/Datasets/University-Release/train",
                                     transforms=transform_train_list, names=['satellite', 'drone'])
    samper = Sampler_University(datasets, 16)
    dataloader = DataLoader(datasets, batch_size=8, num_workers=0, sampler=samper, collate_fn=train_collate_fn)
    for data_s, data_d in dataloader:
        inputs2, labels2, sate_pth, dep_map = data_d
        inputs1, labels1, drone_pth = data_s
        print("drone_label", labels2,)
        print("satellite_label", labels1)

        print('Input:', inputs1.shape, type(inputs1))
        print('depth_map', dep_map.shape, type(dep_map))
        print(type(sate_pth))
        break
