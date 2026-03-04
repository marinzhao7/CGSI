import torch
import torch.nn as nn
from pytorch_pretrained_bert import BertTokenizer, BertModel
import os
from collections import OrderedDict
import torch.nn.functional as F


vis_dim = 768
ctx_dim = 16
meta_net = nn.Sequential(OrderedDict([
    ("linear1", nn.Linear(vis_dim, vis_dim // 16)),
    ("relu", nn.ReLU(inplace=True)),
    ("linear2", nn.Linear(vis_dim // 16, ctx_dim))
])).cuda()


class GeMPool(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1).cuda() * p)
        self.eps = eps

    def forward(self, x):
        x = F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)
        x = x.flatten(1)
        return F.normalize(x, p=2, dim=1)


class InvertedResidualBlock(nn.Module):
    def __init__(self, inp, oup, expand_ratio):
        super(InvertedResidualBlock, self).__init__()
        hidden_dim = int(inp * expand_ratio)
        self.bottleneckBlock = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            nn.Conv2d(hidden_dim, oup, 1, bias=False),
            # nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        return self.bottleneckBlock(x)


class DetailNode(nn.Module):
    def __init__(self):
        super(DetailNode, self).__init__()
        # Scale is Ax + b, i.e. affine transformation
        self.theta_phi = InvertedResidualBlock(inp=384, oup=384, expand_ratio=2)
        self.theta_rho = InvertedResidualBlock(inp=384, oup=384, expand_ratio=2)
        self.theta_eta = InvertedResidualBlock(inp=384, oup=384, expand_ratio=2)
        self.shffleconv = nn.Conv2d(768, 768, kernel_size=1,
                                    stride=1, padding=0, bias=True)

    def separateFeature(self, x):
        z1, z2 = x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:x.shape[1]]
        return z1, z2

    def forward(self, z1, z2):
        # z1, z2 = self.separateFeature(
        #     self.shffleconv(torch.cat((z1, z2), dim=1)))
        z2 = z2 + self.theta_phi(z1)
        z1 = z1 * torch.exp(self.theta_rho(z2)) + self.theta_eta(z2)
        return z1, z2


class DetailFeatureExtraction(nn.Module):
    def __init__(self, num_layers=3):
        super(DetailFeatureExtraction, self).__init__()
        INNmodules = [DetailNode() for _ in range(num_layers)]
        self.net = nn.Sequential(*INNmodules)

    def forward(self, x):
        z1, z2 = x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:x.shape[1]]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        return torch.cat((z1, z2), dim=1)


# de = DetailFeatureExtraction().cuda()

class DPTHead(nn.Module):
    def __init__(self, in_channels=768, mid_channels=256, out_channels=1):
        super(DPTHead, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(mid_channels // 2, mid_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 4),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(mid_channels // 4, mid_channels // 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 8),
            nn.ReLU(inplace=True),
        )

        self.final = nn.Conv2d(mid_channels // 8, out_channels, kernel_size=1)

        # initialize final layer to small values
        nn.init.kaiming_normal_(self.final.weight, a=0, mode='fan_out', nonlinearity='relu')

    def forward(self, x, output_size=(32, 32)):
        """
        x: visual features tensor with shape [B, C, Hf, Wf]
        output_size: optional tuple (H_out, W_out) to upsample final depth map to
        returns: depth map tensor [B, 1, Hf*8, Wf*8] (if not resized) or resized to output_size
        """
        x = self.conv1(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        dep = self.final(x)
        if output_size is not None:
            dep = F.interpolate(dep, size=output_size, mode='bilinear', align_corners=False)
        return dep, x


class Word_Embeding:
    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased').cuda()
        self.model.eval()

    def word_embedding(self, text):
        marked_text = text
        tokenized_text = self.tokenizer.tokenize(marked_text)
        # print(tokenized_text)
        indexed_tokens = self.tokenizer.convert_tokens_to_ids(tokenized_text)
        tokens_tensor = torch.tensor([indexed_tokens]).cuda()
        segments_ids = [1] * len(tokenized_text)
        segments_tensors = torch.tensor([segments_ids]).cuda()
        with torch.no_grad():
            encoded_layers, _ = self.model(tokens_tensor, segments_tensors)

        sentence_embedding = torch.mean(encoded_layers[11], 1)
        return tokens_tensor, segments_tensors, sentence_embedding


class Word_Embeding_2:
    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased').cuda()
        self.model.eval()

    def word_embedding(self, tokens_tensor, segments_tensors):
        with torch.no_grad():
            encoded_layers, _ = self.model(tokens_tensor, segments_tensors)

        sentence_embedding = torch.mean(encoded_layers[11], 1)
        return sentence_embedding


wd = Word_Embeding()
wd_2 = Word_Embeding_2()

# agg = GeMPool()

DINOV2_ARCHS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536,
}

coff = (256 - 121.5) / 53
heights = [256 - coff * i for i in range(1, 54)]
heights.insert(0, 256)

class Fusion(nn.Module):
    def __init__(self, c1, c2, reduction=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c1+c2, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )
    def forward(self, x1, x2):
        return self.conv(torch.cat([x1, x2], dim=1))

class DINOv2(nn.Module):

    def __init__(
            self,
            model_name='dinov2_vitb14',
            num_trainable_blocks=2,
            norm_layer=False,
            return_token=False
    ):
        super().__init__()

        assert model_name in DINOV2_ARCHS.keys(), f'Unknown model name {model_name}'
        # self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model = torch.hub.load('/home/ubuntu-user/zhaorui/CGSI/facebookresearch_dinov2_main',
                                   model_name, source='local')
        self.num_channels = DINOV2_ARCHS[model_name]
        self.num_trainable_blocks = num_trainable_blocks
        self.norm_layer = norm_layer
        self.return_token = return_token
        self.dpt = DPTHead(in_channels=self.num_channels).cuda()
        self.fusion = Fusion(self.num_channels, 256 // 8).cuda()

    def forward(self, x, text='image-01.jpeg', is_text=True):
        # ---------- init useful, text is image path ----------------- #
        sen = []
        tokens = []
        w_embeds = []
        # ---------- loop in a batch ----------------- #
        if is_text:
            for i in text:
                i = str(i)
                # ---------- sen for drone ----------------- #
                if "drone" in i:
                    img_id = int(i.split(os.sep)[-1].split('.')[0].split('-')[1])
                    h = int(heights[img_id-1])
                    id_i = ((img_id-1) % 18) * 20
                    sen.append("The altitude of the drone is %d meters, the angle of the camera is %d" % (h, id_i))

                    # h = i.split(os.sep)[-4]
                    # id_i = i.split(os.sep)[-1][:-4]
                    # sen.append(f"The altitude of the drone is {h} meters, the angle of the camera is {int(id_i) * int((360 / 50))}")

                else:
                    sen.append("The altitude of the satellite is 1000 meters, the angle of the camera is -")

            # ---------- loop in a batch of sen ----------------- #
            for j in sen:
                token_t, segments_tensors, w_embed = wd.word_embedding(j)
                tokens.append(token_t)
                w_embeds.append(w_embed)

            bs_token_t = torch.cat(tokens, dim=0)  # 128, 16
            bs_w_embeds = torch.cat(w_embeds, dim=0)  # 128, 768

        B, C, H, W = x.shape
        x = self.model.prepare_tokens_with_masks(x)

        # First blocks are frozen
        with torch.no_grad():
            for blk in self.model.blocks[:-self.num_trainable_blocks]:
                x = blk(x)
        x = x.detach()

        # Last blocks are trained
        for blk in self.model.blocks[-self.num_trainable_blocks:]:
            x = blk(x)

        if self.norm_layer:
            x = self.model.norm(x)

        t = x[:, 0]   # [B, C] [16, 384]
        f = x[:, 1:]  # torch.Size([16, 28*28, 768])

        vis_t = meta_net(t)  # [128, 16]
        # bs_token_t = bs_token_t + vis_t
        # import pdb; pdb.set_trace()
        vis_avg_pool = torch.mean(vis_t, dim=1)
        vis_avg_pool = vis_avg_pool.unsqueeze(1)
        vis_max_pool = torch.max(vis_t, dim=1)[0]
        vis_max_pool = vis_max_pool.unsqueeze(1)

        prompts = []
        if is_text:
            bs_token_t = bs_token_t + vis_avg_pool
            bs_token_t = bs_token_t + vis_max_pool

            bs, dim = bs_token_t.shape
            for i in range(bs):
                token_shift = bs_token_t[i].unsqueeze(0)
                token_shift[0][6] = torch.round(token_shift[0][6])
                token_shift[0][15] = torch.round(token_shift[0][15])
                token_shift = torch.stack([t.to(torch.int) for t in token_shift])
                text_shift = wd_2.word_embedding(token_shift, segments_tensors)
                prompts.append(text_shift)

            # for token_shift in bs_token_t:
            #     # import pdb; pdb.set_trace()
            #     token_shift = token_shift.unsqueeze(0)  # 16--> [1,16] only need to change h and angle
            #     print(token_shift.shape)
            #     print(token_shift)
            #     # token_shift = torch.stack([torch.round(t).to(torch.int) for t in token_shift])
            #     token_shift[0][6] = torch.round(token_shift[0][6])
            #     token_shift[0][15] = torch.round(token_shift[0][15])
            #     token_shift = torch.stack([t.to(torch.int) for t in token_shift])
            #
            #     text_shift = wd_2.word_embedding(token_shift, segments_tensors)
            #     prompts.append(text_shift)

            prompts = torch.stack(prompts)  # [128, 1, 768]
            bt, nt, ct = prompts.shape[0], prompts.shape[1], prompts.shape[2]
            prompts = prompts.view(bt, ct, nt, 1)

        # work for satellite image ???
        f = f.reshape((B, H // 14, W // 14, self.num_channels)).permute(0, 3, 1, 2)  # torch.Size([8, 768, 28, 28])
        depth, dep_f = self.dpt(f)
        dep_f = nn.functional.interpolate(dep_f, size=f.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fusion(dep_f.detach(), f)

        # f = agg(f)
        # f = f.squeeze(-1).squeeze(-1)
        # print(f.shape)
        if is_text:
            prompts = prompts.expand(-1, -1, 28, 28)
            f = f + prompts.cuda()
        # f = de(f)

        # bt, nt, ct = text.shape[0], text.shape[1], text.shape[2]
        # text = text.view(bt, ct, nt, 1)
        # f = f + text.cuda()

        if self.return_token:
            return f, t
        return f, depth


if __name__ == '__main__':
    a = torch.randn(16, 3, 392, 392)
    f = DINOv2()
    b, c = f(a, is_text=False)
    print(b.shape)
    print(c.shape)
