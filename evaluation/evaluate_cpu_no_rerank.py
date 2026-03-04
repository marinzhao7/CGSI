import scipy.io
import torch
import numpy as np
import time
import argparse


# 根据待查集以及查询集的特征以及标签进行评估
def evaluate(qf, ql, gf, gl):
    query = qf.view(-1, 1)
    # print(query.shape)
    score = torch.mm(gf, query)
    score = score.squeeze(1).cpu()
    score = score.numpy()
    # predict index
    index = np.argsort(score)  # from small to large
    index = index[::-1]

    # 正确的索引
    query_index = np.argwhere(gl == ql)
    good_index = query_index
    # 垃圾索引
    junk_index = np.argwhere(gl == -1)

    ap, cmc = compute_mAP(index, good_index, junk_index)

    return ap, cmc, index, good_index


def compute_mAP(index, good_index, junk_index):
    ap = 0
    cmc = torch.IntTensor(len(index)).zero_()
    if good_index.size == 0:  # if empty
        cmc[0] = -1
        return ap, cmc

    # remove junk_index
    mask = np.in1d(index, junk_index, invert=True)
    index = index[mask]

    # find good_index index
    ngood = len(good_index)
    mask = np.in1d(index, good_index)
    rows_good = np.argwhere(mask == True)
    rows_good = rows_good.flatten()

    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        d_recall = 1.0 / ngood
        precision = (i + 1) * 1.0 / (rows_good[i] + 1)
        if rows_good[i] != 0:
            old_precision = i * 1.0 / rows_good[i]
        else:
            old_precision = 1.0
        ap = ap + d_recall * (old_precision + precision) / 2

    return ap, cmc


parser = argparse.ArgumentParser(description='Training')
# 获取测试地址
parser.add_argument('--model_name', default='evaluation/weights/../XX.mat', type=str, help='test data path')
parser.add_argument('--epoch', default='evaluation/weights/../XX.mat', type=str, help='test epoch')
parser.add_argument('--view', default=1, type=int, help='test view')
opt = parser.parse_args()

epoch = opt.epoch.split('_')[-1].split('.')[0]
view = ''

if opt.view == 1:
    view = 'satellite'
if opt.view == 2:
    view = 'drone'
if opt.view == 3:
    view = 'street'
mat_file = f'evaluation/weights/{opt.model_name}/query_{view}_result_{epoch}.mat'

print(mat_file)

# 读取保存的结果文件
# mat_file = '/home/sun/Desktop/geo-localization/CGSI/evaluation/weights/university_graph-text/query_satellite_result_last.mat'
result = scipy.io.loadmat(mat_file)
query_feature = torch.FloatTensor(result['query_f']).cuda()  # query_feature 是所有查询集特征的集合
query_label = result['query_label'][0]

gallery_feature = torch.FloatTensor(result['gallery_f']).cuda()
gallery_label = result['gallery_label'][0]

test_name = result['name']
query_name = result['query_name']
gallery_name = result['gallery_name']

# visual
from sklearn import metrics
import matplotlib.pyplot as plt
import os
import random
from scipy.stats import norm
dismat = 1 - torch.mm(query_feature, gallery_feature.t())
dismat = dismat.cpu().numpy()


def plot_roc_curve(fpr, tpr, name='model', fig=None):
    if fig is None:
        fig = plt.figure()
        plt.semilogx(np.arange(0, 1, 0.01), np.arange(0, 1, 0.01), 'r', linestyle='--', label='Random guess')
        plt.semilogx(fpr, tpr, color=(random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1)),
                     label='ROC curve with {}'.format(name))
        plt.title('Receiver Operating Characteristic')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='best')
        return fig


def plot_distribution(pos, neg, name='model', fig=None):
    if fig is None:
        fig = plt.figure()
    pos_color = (random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1))
    n, bins, _ = plt.hist(pos, bins=80, alpha=0.7, density=True, rwidth=0.8,
    color=pos_color,
    label='positive with {}'.format(name))
    mu = np.mean(pos)
    sigma = np.std(pos)
    y = norm.pdf(bins, mu, sigma) # fitting curve
    plt.plot(bins, y, color=pos_color) # plot y curve

    neg_color = (random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1))
    n, bins, _ = plt.hist(neg, bins=80, alpha=0.5, density=True, rwidth=0.8,
    color=neg_color,
    label='negative with {}'.format(name))
    mu = np.mean(neg)
    sigma = np.std(neg)
    y = norm.pdf(bins, mu, sigma) # fitting curve
    plt.plot(bins, y, color=neg_color) # plot y curve

    plt.xticks(np.arange(0, 0.5, 0.1))
    plt.title('positive and negative pairs distribution')
    plt.legend(loc='best')
    return fig


pos = []
neg = []

CMC = torch.IntTensor(len(gallery_label)).zero_()
ap = 0.0

print('calculate distance')
since = time.time()
# for i in range(len(query_label)):
for i, q in enumerate(query_label):
    ap_tmp, CMC_tmp, indices, matches = evaluate(query_feature[i], query_label[i], gallery_feature, gallery_label)
    if CMC_tmp[0] == -1:
        continue
    CMC = CMC + CMC_tmp
    ap += ap_tmp
    # -------------- visual --------------- #
    order = indices
    cmc = CMC_tmp
    sort_idx = order
    ind_pos = np.where(cmc == 0)[0]
    q_dist = dismat[i]
    pos.extend(q_dist[sort_idx[ind_pos]])
    ind_neg = np.where(cmc == 1)[0]
    neg.extend(q_dist[sort_idx[ind_neg]])
scores = np.hstack((pos, neg))
labels = np.hstack((np.zeros(len(pos)), np.ones(len(neg))))
fpr, tpr, thresholds = metrics.roc_curve(labels, scores)

plot_roc_curve(fpr, tpr)
filepath = os.path.join('./', "roc.jpg")
plt.savefig(filepath)

pos = np.array(pos)
neg = np.array(neg)
plot_distribution(pos, neg)
filepath = os.path.join('./', "distribute.jpg")
plt.savefig(filepath)
# -------------- visual --------------- #

time_elapsed = time.time() - since
print('complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

CMC = CMC.float()
CMC = CMC / len(query_label)  # average CMC
# print(round(len(gallery_label) * 0.01))
print('Recall@1:%.2f Recall@5:%.2f Recall@10:%.2f Recall@top1:%.2f AP:%.2f' % (
    CMC[0] * 100, CMC[4] * 100, CMC[9] * 100, CMC[round(len(gallery_label) * 0.01)] * 100, ap / len(query_label) * 100))
print("--" * 50 + '\n')
