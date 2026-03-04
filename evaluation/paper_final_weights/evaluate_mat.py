import scipy.io
import torch
import numpy as np
import time
import argparse

from sklearn import metrics
import matplotlib.pyplot as plt
import random
from scipy.stats import norm

parser = argparse.ArgumentParser(description='Testing')
parser.add_argument('--absolute_path',
                    default='/home/ubuntu-user/Desktop/plz_dont_move/knowledge_distillation/evaluation', type=str)
parser.add_argument('--test_weight', default='none', type=str)
parser.add_argument('--save_path', type=str, help='evaluation/')
parser.add_argument('--mode', default='D2S', type=str)
parser.add_argument('--weather_id', default=0, type=int)
opt = parser.parse_args()

# --------------------- 读取保存的结果文件 --------------------- #
mat_file = f'./university_text2-graph/query_drone_result_last.mat'
print("--" * 50)
print("load from:", mat_file)


def evaluate(qf, ql, gf, gl):
    query = qf.view(-1, 1)
    score = torch.mm(gf, query)
    score = score.squeeze(1).cpu()
    score = score.numpy()
    index = np.argsort(score)  # predict index from small to large
    index = index[::-1]
    query_index = np.argwhere(gl == ql)  # 正确的索引
    good_index = query_index
    junk_index = np.argwhere(gl == -1)  # 垃圾索引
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


# --------------------- visual --------------------- #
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
    y = norm.pdf(bins, mu, sigma)  # fitting curve
    plt.plot(bins, y, color=pos_color)  # plot y curve

    neg_color = (random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1))
    n, bins, _ = plt.hist(neg, bins=80, alpha=0.5, density=True, rwidth=0.8,
                          color=neg_color,
                          label='negative with {}'.format(name))
    mu = np.mean(neg)
    sigma = np.std(neg)
    y = norm.pdf(bins, mu, sigma)  # fitting curve
    plt.plot(bins, y, color=neg_color)  # plot y curve

    plt.xticks(np.arange(0, 0.5, 0.1))
    plt.title('positive and negative pairs distribution')
    plt.legend(loc='best')
    return fig


# ------------------------ 在 mat 文件中存储了 特征和特征对应的标签 ------------------------ #
result = scipy.io.loadmat(mat_file)
query_feature = torch.FloatTensor(result['query_f']).cuda()
query_label = result['query_label'][0]  # 0-836

gallery_feature = torch.FloatTensor(result['gallery_f']).cuda()
gallery_label = result['gallery_label'][0]
gallery_label_light = gallery_label[::54]  # 0-1651

samples_per_class = 54
aggregated_features = []
for i in range(951):
    class_features = result['gallery_f'][i * samples_per_class: (i + 1) * samples_per_class]

    # Option 1: Simple mean pooling
    aggregated_feature = np.mean(class_features, axis=0)

    # Option 2: Advanced manifold learning and clustering
    # reducer = UMAP(n_components=512, metric='cosine')
    # reduced_features = reducer.fit_transform(class_features)
    # representative_index = np.argmin(np.sum((reduced_features - np.mean(reduced_features, axis=0))**2, axis=1))
    # aggregated_feature = class_features[representative_index]

    aggregated_features.append(aggregated_feature)
aggregated_features = torch.FloatTensor(np.array(aggregated_features)).cuda()

test_name = result['name']
query_name = result['query_name']
gallery_name = result['gallery_name']
print("query feature:", query_feature.shape, "gallery feature:", gallery_feature.shape)

dismat = 1 - torch.mm(query_feature, gallery_feature.t())
# dismat = 1 - torch.mm(query_feature, aggregated_features.t())
dismat = dismat.cpu().numpy()
pos = []
neg = []

CMC = torch.IntTensor(len(gallery_label)).zero_()
# CMC = torch.IntTensor(len(gallery_label_light)).zero_()
ap = 0.0

print('calculate distance')
since = time.time()

for i, q in enumerate(query_label):
    ap_tmp, CMC_tmp, indices, matches = evaluate(query_feature[i], query_label[i], gallery_feature, gallery_label)
    # ap_tmp, CMC_tmp, indices, matches = evaluate(query_feature[i], query_label[i], aggregated_features, gallery_label_light)

    if CMC_tmp[0] == -1:
        continue
    CMC = CMC + CMC_tmp
    ap += ap_tmp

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

# --------------------- visual --------------------- #
# output_dir = os.path.join(absolute_path, opt.model_name, "visual")
# os.makedirs(output_dir, exist_ok=True)
#
# plot_roc_curve(fpr, tpr)
# filepath = os.path.join(f'{absolute_path}/{opt.model_name}/visual', f"{opt.model_name}_{opt.test_weight}_roc.jpg")
# plt.savefig(filepath)
#
# pos = np.array(pos)
# neg = np.array(neg)
# plot_distribution(pos, neg)
# filepath = os.path.join(f'{absolute_path}/{opt.model_name}/visual',
#                         f"{opt.model_name}_{opt.test_weight}_distribute.jpg")
# plt.savefig(filepath)
# # --------------------- visual --------------------- #

time_elapsed = time.time() - since
print('complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

CMC = CMC.float()
CMC = CMC / len(query_label)  # average CMC

print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
print('Recall@1:%.2f Recall@5:%.2f Recall@10:%.2f Recall@top1:%.2f AP:%.2f' % (
    CMC[0] * 100, CMC[4] * 100, CMC[9] * 100, CMC[round(len(gallery_label) * 0.01)] * 100, ap / len(query_label) * 100))
print("--" * 50 + '\n')
