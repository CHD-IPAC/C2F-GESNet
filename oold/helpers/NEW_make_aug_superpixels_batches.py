import numpy as np
import os
import os.path as osp
import torch
print(torch.__version__)
from skimage.segmentation import slic
from skimage.util import img_as_float
import matplotlib.pyplot as plt
import numpy as np
print(np.__version__)
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from skimage.segmentation import slic,mark_boundaries
from sklearn import preprocessing
from skimage import io
from helpers.augmentations import RandomHorizontallyFlip, RandomVerticallyFlip, \
    RandomTranspose, Compose
from helpers.honghu import create_splits
from torch_geometric.data import Data
import cv2
from PIL import Image
import shutil
from scipy.io import loadmat
import cv2 as cv
import joblib

# Constructing graphs by shifting
# grid是逐个超像素内部像素点组成了网格，然后是原来像素点的位置是这个像素点按顺序的标号，其他的是-1
# 函数返回的是一个列表 edge_index，其中每一项都是一个列表或元组，包含两个元素，
# 对应连接在一起的两个像素点的索引。
def get_grid_adj(grid):
    # 初始化一个空的列表，用于存储图中所有的边
    edge_index = list()
    # 上偏移
    a = np.full_like(grid, -1, dtype=np.int32)
    # a相当于grid向上偏移了一个像素的版本,a[:-1]是a从第0行到倒数第二行
    a[:-1] = grid[1:]
    # 新加一个通道维度，在这上面stack变为（h，w，2）
    adj = np.stack([grid, a], axis=-1)
    # 将不是-1的点置为True
    mask = adj != -1
    # np.logical_and操作，它只保留两者都为True的元素。这是为了选取本身像素点和在他上面存在像素点的边
    # 仅保留那些同时满足以下两个条件的像素点索引对
    mask = np.logical_and(mask[..., 0], mask[..., 1])
    # 提取结果 tmp 是一个一维数组，其中每两个连续的元素表示一对相邻的有效像素点索引
    tmp = adj[mask]
    tmp = tmp.tolist()
    # 这一行将 tmp 列表中的有效边对追加到 edge_index 列表中
    edge_index += tmp
    # 下偏移
    a = np.full_like(grid, -1, dtype=np.int32)
    a[1:] = grid[:-1]
    adj = np.stack([grid, a], axis=-1)
    mask = adj != -1
    mask = np.logical_and(mask[..., 0], mask[..., 1])
    tmp = adj[mask]
    tmp = tmp.tolist()
    edge_index += tmp
    # 左偏移
    a = np.full_like(grid, -1, dtype=np.int32)
    a[:, :-1] = grid[:, 1:]
    adj = np.stack([grid, a], axis=-1)
    mask = adj != -1
    mask = np.logical_and(mask[..., 0], mask[..., 1])
    tmp = adj[mask]
    tmp = tmp.tolist()
    edge_index += tmp
    # 右偏移
    a = np.full_like(grid, -1, dtype=np.int32)
    a[:, 1:] = grid[:, :-1]
    adj = np.stack([grid, a], axis=-1)
    mask = adj != -1
    mask = np.logical_and(mask[..., 0], mask[..., 1])
    tmp = adj[mask]
    tmp = tmp.tolist()
    edge_index += tmp
    return edge_index


# Getting graph list
# 每个超像素内部像素的特征和邻接信息
def get_graph_list(data, seg, save_pixelnodes_feature):
    graph_node_feature = []
    graph_edge_index = []
    for i in np.unique(seg):
        # 获取节点特征
        graph_node_feature.append(data[seg == i])
        # 获取邻接信息
        # x 和 y 是两个一维数组，分别表示属于超像素区域 i 的像素点的行坐标和列坐标
        x, y = np.nonzero(seg == i)
        n = len(x)
        # 最小和最大行列坐标
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        # 初始值为 - 1，这里的 -1 表示该位置不包含有效的像素点（即该位置不属于当前超像素 i）
        grid = np.full((x_max - x_min + 1, y_max - y_min + 1), -1, dtype=np.int32)
        # x_hat, y_hat是在之前步骤中计算得到的相对坐标，都是数组
        x_hat, y_hat = x - x_min, y - y_min
        # 将超像素区域内每个像素点的索引（编号）存储到grid的相应位置
        grid[x_hat, y_hat] = np.arange(n)
        graph_edge_index.append(get_grid_adj(grid))
    graph_list = []
    # 数据变换
    # 每个超像素特征和对应的邻接信息
    # node通常是一个二维张量，形状为 (num_nodes, num_node_features)，每个超像素的内部像素点
    # edge_index通常是一个二维张量，形状为 (2, num_edges)，每一列表示一条边的两个端点，第一行存储源节点的索引，第二行存储目标节点的索引
    for node, edge_index in zip(graph_node_feature, graph_edge_index):
        node = torch.tensor(node, dtype=torch.float)
        edge_index = torch.tensor(edge_index, dtype=torch.long).T
        # 同一原始 data 对象的节点在批次中 batch 属性值一定相同（因此在一个data对象里只要指定了正确的节点数，后续形成一个批次后的subgraph.batch属性一定正确）
        # 类似的，如果节点总数没指定或者计算不正确，edge_index 的偏移就会出错。
        if save_pixelnodes_feature:
            graph_list.append(Data(node, edge_index=edge_index))  # 这里也可以不传入node，然后再指定num_nodes=node.size(0)（如此这般就不会把subgraph.batch弄错），并在dataloader中将hsi传入即可。
        else:
        # 也可以不传edge_index,因为模型没有用内部边,这只是为了做消融实验
            graph_list.append(Data(edge_index=edge_index, num_nodes=node.size(0)))  # 注意属性是num_nodes而不是num_node，名称必须写对
        # 最后，graph_list 中将包含数个 Data 对象，每个对象表示一个超像素的图数据
    return graph_list

def get_edge_index(segment):
    if isinstance(segment, torch.Tensor):
        segment = segment.numpy()
    # 扩张
    img = segment.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    expansion = cv.dilate(img, kernel)
    mask = segment == expansion
    mask = np.invert(mask)
    # 构图
    # 遍历边界像素，寻找相邻的超像素对
    h, w = segment.shape
    edge_index = set()  # 用于存储边的信息
    # 8个方向
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    indices = list(zip(*np.nonzero(mask)))  # 获取mask中为True的像素坐标,即边界点
    for x, y in indices:
        for dx, dy in directions:
            adj_x, adj_y = x + dx, y + dy
            if -1 < adj_x < h and -1 < adj_y < w:
                source, target = segment[x, y], segment[adj_x, adj_y]
                if source != target:
                    edge_index.add((source, target))
                    edge_index.add((target, source))
    return torch.tensor(list(edge_index), dtype=torch.long).T, edge_index


def SegmentsLabelProcess(labels):
    labels = np.array(labels, np.int64)
    H, W = labels.shape
    # 提取标签矩阵中的所有唯一标签，并将它们存储在 ls 列表中。
    ls = list(set(np.reshape(labels, [-1]).tolist()))
    # 创建一个字典 dic，将每个唯一标签映射到一个连续的整数索引
    dic = {}
    for i in range(len(ls)):
        dic[ls[i]] = i

    new_labels = labels
    for i in range(H):
        for j in range(W):
            new_labels[i, j] = dic[new_labels[i, j]]
    return new_labels

# Original
# def global_get_bigA(max_count, small_count, small_sigment):
#     bigA = np.zeros([max_count, max_count], dtype=np.float32)
#     A = np.ones([small_count, small_count], dtype=np.float32)   # !!!!!全部置为1
#     # print("A.shape", A.shape)
#     (h, w) = small_sigment.shape
#     # 遍历每个像素位置，检查其周围的 2x2 邻域，2是最基本的单位了
#     for i in range(h - 2):
#         for j in range(w - 2):
#             sub = small_sigment[i:i + 2, j:j + 2]
#             sub_max = np.max(sub).astype(np.int32)
#             sub_min = np.min(sub).astype(np.int32)
#             # 如果当前 2x2 邻域内有不同的超像素
#             if sub_max != sub_min:
#                 idx1 = sub_max
#                 idx2 = sub_min
#                 # 如果邻接矩阵中已经有这两个超像素的相似性值，则跳过
#                 if A[idx1, idx2] != 0:
#                     continue
#                 # 保持对称性
#                 A[idx1, idx2] = A[idx2, idx1] = 1      # 说明A除过主对角线上为0之外全是正数(错误，是相邻的不同的超像素之间为正数)
#     bigA[:small_count, :small_count] = A
#     return bigA

# ORI
# def graph_get_bigA(max_count, num_superpixels, superpixel_map):
#     bigA = np.zeros((max_count, max_count), dtype=np.float32)
#     A = np.zeros((num_superpixels, num_superpixels), dtype=np.float32)
#
#     h, w = superpixel_map.shape
#     for i in range(h - 1):
#         for j in range(w - 1):
#             sub = superpixel_map[i:i + 2, j:j + 2]
#             unique_labels = np.unique(sub)
#             for idx1 in unique_labels:
#                 for idx2 in unique_labels:
#                     if idx1 != idx2:
#                         A[idx1, idx2] = A[idx2, idx1] = 1.0  # 可设为 exp(0)=1 或具体相似度
#
#     np.fill_diagonal(A, 1.0)    # 是否对角线填充1
#     bigA[:num_superpixels, :num_superpixels] = A
#     return bigA

# def graph_get_bigA(max_count, num_superpixels, superpixel_map):
#     bigA = np.zeros((max_count, max_count), dtype=np.float32)
#     A = np.zeros((num_superpixels, num_superpixels), dtype=np.float32)
#
#     # h, w = superpixel_map.shape
#     (h, w) = superpixel_map.shape
#     for i in range(h - 2):
#         for j in range(w - 2):
#             sub = superpixel_map[i:i + 2, j:j + 2]
#             sub_max = np.max(sub).astype(np.int32)
#             sub_min = np.min(sub).astype(np.int32)
#             # if len(sub_set)>1:
#             if sub_max != sub_min:
#                 idx1 = sub_max
#                 idx2 = sub_min
#                 if A[idx1, idx2] != 0:
#                     continue
#
#                 diss = 1
#                 A[idx1, idx2] = A[idx2, idx1] = diss
#
#     np.fill_diagonal(A, 1.0)  # 是否对角线填充1
#     bigA[:num_superpixels, :num_superpixels] = A
#     return bigA

class SLIC(object):
    # 分割数 n_segments表示算法希望将图像划分为的超像素数量，但实际得到的超像素数量可能会有所不同、紧凑度 compactness、最大迭代次数 max_iter
    # HSI这里是经过归一化后的
    # 这里的HSI是被降维过的，通道数是n_class-1
    def __init__(self, HSI, mask, rate, labels, n_segments, compactness, sigma, min_size_factor, max_size_factor, fold_file):
        # 这个HSI是LDA后的结果
        self.n_segments = n_segments  # 分割数
        self.compactness = compactness
        self.max_iter = 20
        self.min_size_factor = min_size_factor
        self.max_size_factor = max_size_factor
        self.sigma = sigma
        height, width, bands = HSI.shape
        data = np.reshape(HSI, [height * width, bands])
        # 将数据按列进行标准化处理
        minMax = preprocessing.StandardScaler()
        data = minMax.fit_transform(data)  # 每个光谱通道变成了均值为 0、标准差为 1 的标准正态分布。
        self.data = np.reshape(data, [height, width, bands])  # 将输入的高光谱图像 HSI 进行标准化处理
        self.labels = labels
        self.mask = mask
        self.fold_file = fold_file
        self.rate = rate

    def get_Q_and_S_and_Segments(self, orginal_data, is_training, Horizon, Vertically, Transpose, save_pixelnodes_feature):
        img = self.data    # 经过按列标准化处理的图像
        (h, w, d) = img.shape
        # 使用 SLIC 算法对图像进行超像素分割，n_segments超像素的目标数量，超像素的紧凑度由 compactness 参数控制，值越高，超像素越接近于正方形；值越低，超像素的形状会更加自由
        # sigma高斯平滑的标准差，enforce_connectivity=True确保每个超像素都是连通的，start_label决定分割后标签数组的起始值
        # max_size_factor这个因子乘以图像的大小来确定每个超像素的最大像素数量，防止生成过大的超像素
        # segments 是由 SLIC 算法同时考虑像素的空间位置和光谱特征来计算相似性生成的超像素标签二维矩阵，SLIC 类中的 get_Q_and_S_and_Segments 方法生成并处理这些数据
        # 如果 segments[i, j] = k，则表示位置 (i, j) 处的像素属于超像素 k，与原始gt无关。segments 的形状应该与 labels 的形状相同。
        segments = slic(img, n_segments=self.n_segments, compactness=self.compactness,
                        convert2lab=False, sigma=self.sigma, enforce_connectivity=True,
                        min_size_factor=self.min_size_factor, max_size_factor=self.max_size_factor, slic_zero=False,
                        start_label=0, mask=self.mask)

        # 在生成超像素时，SLIC 算法可能不保证标签是连续的，尤其是在超像素数目比较大的情况下。
        # 标签的分配顺序可能不是从 0 到 n-1，这可能导致某些标签缺失或标签序列中断。例如，超像素的标签可能是 [0, 1, 3, 5, 7]，
        # 而 segments.max() 返回的是 7，但实际的超像素个数是 5（不包括 2, 4, 6）。
        if segments.max() + 1 != len(list(set(np.reshape(segments, [-1]).tolist()))):  # 如果生成的超像素的个数和类别数不一致
            segments = SegmentsLabelProcess(segments)
        self.segments = segments
        superpixel_count = segments.max() + 1
        # print(superpixel_count)  196
        self.superpixel_count = superpixel_count
        # print("superpixel_count", superpixel_count)

        ##################################### 显示超像素图片 ######################################

        # out = mark_boundaries(img[:, :, [0, 1, 2]], segments)
        # fig, ax = plt.subplots(figsize=(out.shape[1] / 100, out.shape[0] / 100), dpi=100)
        # ax.imshow(out)
        # ax.axis('off')
        # plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        # plt.show()

        # 以下是RGB
        # def wavelength_to_band(wavelength, start=400, end=1000, bands=270):
        #     return int((wavelength - start) / (end - start) * (bands - 1))
        #
        # r = wavelength_to_band(650)  # 通道大约 124
        # g = wavelength_to_band(550)  # 通道大约 74
        # b = wavelength_to_band(450)  # 通道大约 24
        # img_1 = io.imread('G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Collection\WHU-Hi-HongHu.tif').transpose(1,2,0)[12:, 27:, ]
        # # (928, 448)
        # rgb = np.stack([img_1[:, :, r], img_1[:, :, g], img_1[:, :, b]], axis=-1)
        # rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())  # 归一化处理
        #
        # from skimage.segmentation import mark_boundaries
        # import matplotlib.pyplot as plt
        # out = mark_boundaries(rgb, segments)
        # plt.figure(figsize=(8, 8))
        # plt.imshow(out)
        # plt.axis('off')
        # plt.show()

        ##################################### 显示超像素图片 ######################################

        segments_whole = segments
        # segments = np.reshape(segments, [-1])  # 展成一维
        # S = np.zeros([superpixel_count, d], dtype=np.float32)  # 这个矩阵用于存储每个超像素的平均特征
        # Q = np.zeros([w * h, superpixel_count], dtype=np.float32)  # 这个矩阵用于标记每个像素所属的超像素，如果一个像素属于某个超像素，则在对应的位置上值为1，否则为0。
        # x = np.reshape(img, [-1, d])  # 将高光谱图像 img 展平成二维数组，其中每一行代表一个像素的光谱特征
        # for i in range(superpixel_count):
        #     idx = np.where(segments == i)[0]  # 找出所有属于第 i 个超像素的像素索引
        #     count = len(idx)
        #     pixels = x[idx]  # 取出这些像素点的各通道光强值
        #     superpixel = np.sum(pixels, 0) / count  # 计算这些像素点的各通道光强值的平均值，这里也隐含着忽视同物异谱!!!!!!!!
        #     S[i] = superpixel  # 把第i行放为superpixel，即属于第i个超像素的所有像素点的各通道光强值的平均值
        #     Q[idx, i] = 1

        # self.S = S
        # self.Q = Q
        # np.save('G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Collection\\large_superpixels_train_HongHu.npy', large_superpixels_numpy)
        # print('large_superpixels_train_HongHu has already saved')

        ################找出最大值，用作Q和A的列数################
        self.max_superpixels_num = 0
        for xx in range(0, h, 32):
            for yy in range(0, w, 32):
                mask_patch = self.mask[xx:xx + 32, yy:yy + 32]
                if mask_patch.any():
                    seg = segments_whole[xx:xx + 32, yy:yy + 32]
                    seg = SegmentsLabelProcess(seg)
                    seg_count = seg.max() + 1
                    if seg_count > self.max_superpixels_num:
                        self.max_superpixels_num = seg_count
        print('The max_superpixels_num is', self.max_superpixels_num)   # 但不同增强的self.max_superpixels_num不同，所以在代码的最后又加入了padding
        ################找出最大值，用作Q和A的列数################

        for xx in range(0, h, 32):
            for yy in range(0, w, 32):
                mask_patch = self.mask[xx:xx + 32, yy:yy + 32]
                # test和train的时候的superpixels的切片正好都放在这里
                if mask_patch.any():
                    if Horizon:
                        name = 'image_{}_{}_Horizon'.format(xx, yy)
                    elif Vertically:
                        name = 'image_{}_{}_Vertically'.format(xx, yy)
                    elif Transpose:
                        name = 'image_{}_{}_Transpose'.format(xx, yy)
                    else:
                        name = 'image_{}_{}'.format(xx, yy)
                    # 超像素的label小块
                    segments_patch = segments_whole[xx:xx + 32, yy:yy + 32]
                    resegments_patch = SegmentsLabelProcess(segments_patch)  # 此时还是32*32，从0开始

                    if np.all(resegments_patch == 0):
                        print(f"❗ 警告: {name} 的seg结果全为0")

                    resegments_dir = osp.join('//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_segments_patch'.format(
                            self.fold_file, int(self.rate * 100), scale))
                    save_path = osp.join(resegments_dir, name + ".npy")
                    os.makedirs(resegments_dir, exist_ok=True)
                    np.save(save_path, resegments_patch)

                    orginal_data_patch = orginal_data[xx:xx + 32, yy:yy + 32]

                    # 构造子图列表
                    graph_list = get_graph_list(orginal_data_patch, resegments_patch, save_pixelnodes_feature)
                    if save_pixelnodes_feature:    # 对比模型中只有GiG和LG-GCN需要内部图像素节点特征
                        graph_dir = osp.join(
                            '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//GiG_{}_graph_list'.format(
                                self.fold_file, int(self.rate * 100), scale))
                    else:
                        graph_dir = osp.join(
                            '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_graph_list'.format(
                                self.fold_file, int(self.rate * 100), scale))
                    graph_save_path = osp.join(graph_dir, name + ".pkl")
                    os.makedirs(graph_dir, exist_ok=True)
                    torch.save(graph_list, graph_save_path)

                    # 大图的边索引
                    edge_index, _ = get_edge_index(resegments_patch)
                    edge_dir = osp.join('//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_edge_index'.format(self.fold_file, int(self.rate * 100), scale))
                    edge_save_path = osp.join(edge_dir, name + ".npy")
                    os.makedirs(edge_dir, exist_ok=True)
                    np.save(edge_save_path, edge_index if isinstance(edge_index, np.ndarray) else edge_index.cpu().numpy())

        print('The small 32*32 graph_list,edge_index and resegments_patch have been saved in {}\Image32_step_patch\superpixels\{}%'.format(self.fold_file, int(self.rate*100)))


class LDA_SLIC(object):
    # ls = rdSLIC.LDA_SLIC(data, train_gt, class_num-1)   print(train_gt.shape),(145, 145)
    def __init__(self, data, labels, n_component, mask, fold_file, rate):
        self.data = data
        self.init_labels = labels
        self.curr_data = data
        self.n_component = n_component
        self.height, self.width, self.bands = data.shape
        self.x_flatt = np.reshape(data, [self.width * self.height, self.bands])
        self.y_flatt = np.reshape(labels, [self.height * self.width])
        self.labes = labels
        self.mask = mask
        self.fold_file = fold_file
        self.rate = rate

    # 使用过滤后的数据 x 和对应的标签 y 进行LDA训练。然后将所有数据投影到新的低维空间，形状为 (height * width, n_classes - 1)
    # 降维后的数据更易于后续的超像素分割，提升分割效果和计算效率
    def LDA_Process(self, curr_labels, is_training, Horizon, Vertically, Transpose):  # 被调用
        if is_training:
            curr_labels = np.reshape(curr_labels, [-1])
        # print(np.unique(curr_labels))
            idx = np.where(curr_labels != 0)[0]  # 排除背景
        # 找到数据和其对应的labels
            x = self.x_flatt[idx]
            y = curr_labels[idx]
    # print(np.unique(y))[0.  1.  2.  3.  4.  5.  6.  7.  8.  9. 10. 11. 12. 13. 14. 15. 16. 17. 18. 19. 20. 21. 22.]
        # 目标是找到一个投影方向，使得投影后类内差异最小化，类间差异最大化，从而提高分类效果
            lda = LinearDiscriminantAnalysis()  # n_components的默认值是None，表示使用所有可能的投影维度，这个最大维度等于类别数减1。
            lda.fit(x, y - 1)  # 训练LDA模型
            if not Horizon and not Vertically and not Transpose:
                joblib.dump(lda, "lda_model.pkl")
        # 使用训练好的LDA模型将数据投影到低维空间
            X_new = lda.transform(self.x_flatt)
        else:
            lda_loaded = joblib.load("lda_model.pkl")
            X_new = lda_loaded.transform(self.x_flatt)
        print('LDA has done')
        # -1处应当是类别数-1
        # print(np.reshape(X_new, [self.height, self.width, -1]).shape)  (928, 448, 22)
        return np.reshape(X_new, [self.height, self.width, -1])

    def SLIC_Process(self, img, is_training, scale_num, Horizon, Vertically, Transpose, save_pixelnodes_feature):  # 被调用
        # print(img.shape)  (145, 145, 15)
        n_segments_init = int(scale_num)
        # n_segments_init = self.height * self.width / scale  # 想要的超像素个数
        # print("n_segments_init",n_segments_init)                      #  210.25
        myslic = SLIC(img, self.mask, self.rate, n_segments=n_segments_init, labels=self.labes, compactness=1, sigma=1, min_size_factor=0.1,
                      max_size_factor=2, fold_file=self.fold_file)
        # print(img.shape)    (928, 448, 7)
        # Q是每个像素属于哪一个超像素，S是每个超像素内部小像素点的像素值，segments是labels换为了超像素标号
        myslic.get_Q_and_S_and_Segments(self.data, is_training, Horizon, Vertically, Transpose, save_pixelnodes_feature)

    def simple_superpixel(self, is_training, scale_num, Horizon, Vertically, Transpose, save_pixelnodes_feature):
        curr_labels = self.init_labels
        X = self.LDA_Process(curr_labels, is_training, Horizon, Vertically, Transpose)  # 降维（类别数-1）,但是对self.x_flatt进行排除背景后降维
        # print(X.shape)  (928, 448, 22)
        self.SLIC_Process(X, is_training, scale_num, Horizon, Vertically, Transpose, save_pixelnodes_feature)

    # 直接进行SLIC超像素分割，不进行LDA降维。
    # def simple_superpixel_no_LDA(self, scale_num):
    #     Q, S, A, Seg = self.SLIC_Process(self.data, scale_num)
    #     return Q, S, A, Seg


def get_labels(dataset):
    if dataset == 'HongHu':
        return np.asarray(
            [
                [0,   0,   0],# 0
                [0, 139,   0],# 1
                [0,   0, 255],
                [255, 255, 0],
                [0, 255, 255],#4
                [255, 0, 255],
                [139, 139, 0],
                [0, 139, 139],
                [0, 255,   0],
                [0,   0, 139],#19
                [255, 127,80],
                [127, 255, 0],
                [218,112,214],
                [46, 139, 87],
                [131 ,111, 255],#14
                [255, 165, 0],
                [127,255,212],
                [196, 196, 0],
                [255,  0,  0],
                [205,  0,  0],#19
                [139,  0,  0],
                [255, 205, 0],
                [139, 205, 139]#22
            ])
    elif dataset == 'LongKou':
        return np.asarray(
            [
                [0, 0, 0],
                [0, 139, 0],
                [0, 0, 255],
                [255, 255, 0],
                [0, 255, 255],  # 4
                [255, 0, 255],
                [139, 139, 0],
                [0, 139, 139],
                [0, 255, 0],
                [0, 0, 139],  # 9
            ]
        )
    elif dataset == 'HanChuan':
        return np.asarray(
            [
                [0, 0,   0], # 0
                [0, 139, 0],
                [0, 0, 255],
                [255, 255, 0],
                [0, 255, 255],  # 4
                [255, 0, 255],
                [139, 139, 0],
                [0, 139, 139],
                [0, 255, 0],
                [0, 0, 139],  # 9
                [255, 127, 80],
                [127, 255, 0],
                [218, 112, 214],
                [46, 139, 87],
                [131 ,111, 255],#14
                [255, 165, 0],
                [127, 255, 212],
            ]
        )



def encode_segmap(mask, dataset):
    mask = mask.astype(int)
    label_mask = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.int16)
    for ii, label in enumerate(get_labels(dataset)):
        # print('dayin ii',ii,label)
        label_mask[np.where(np.all(mask == label, axis=-1))[:2]] = ii
    label_mask = label_mask.astype(int)
    return label_mask

augs = []
augs.append(RandomHorizontallyFlip(p=1.0))  #水平翻转
augs_Horizon = Compose(augs)

augs2 = []
augs2.append(RandomVerticallyFlip(p=1.0))  #随机垂直翻转
augs_Vertically = Compose(augs2)

augs3 = []
augs3.append(RandomTranspose(p=1.0))  #转置
augs_Transpose = Compose(augs3)



def make_aug_superpixels_batches(data_dir, file_txt, label_dir, rate, number, is_training, dataset, save_pixelnodes_feature):  # number是有多少个块
    global height, width, band, fold_file, scale_num, num_class, original_labels
    if dataset == 'Qingyun':
        data1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Qingyun//Collection//QUH-Qingyun.mat")
        data = data1['Chengqu']
        image_hsi_rad = data[:864, :1344, :]
        labels1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Qingyun//Collection//QUH-Qingyun_GT.mat")
        original_labels = labels1['ChengquGT'][:864, :1344]
    elif dataset == 'Tangdaowan':
        data1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Tangdaowan//Collection//QUH-Tangdaowan.mat")
        data = data1['Tangdaowan']
        image_hsi_rad = data[:1728, 28:, :]
        labels1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Tangdaowan//Collection//QUH-Tangdaowan_GT.mat")
        original_labels = labels1['TangdaowanGT'][:1728, 28:]
    elif dataset == 'Pingan':
        data1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Pingan//Collection//QUH-Pingan.mat")
        data = data1['Haigang']
        image_hsi_rad = data[:1216, :992, :]
        labels1 = loadmat(r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//QUH-Pingan//Collection//QUH-Pingan_GT.mat")
        original_labels = labels1['HaigangGT'][:1216, :992]
    else:
        folder_dir = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//WHU-Hi-{}//Collection'.format(dataset)
        image_hsi_rad = io.imread(osp.join(folder_dir, 'WHU-Hi-{}.tif'.format(dataset)))
        if dataset == 'HanChuan':
            image_hsi_rad = np.transpose(image_hsi_rad, [1, 2, 0])[1:,15:,:]
            original_labels = io.imread(osp.join(folder_dir, 'label.tif'))[1:,15:,:]
        elif dataset == 'LongKou':
            image_hsi_rad = np.transpose(image_hsi_rad, [1, 2, 0])[6:,16:,:]
            original_labels = io.imread(osp.join(folder_dir, 'label.tif'))[6:,16:,:]
        elif dataset == 'HongHu':
            image_hsi_rad = np.transpose(image_hsi_rad, [1, 2, 0])[12:, 27:, :]
            original_labels = io.imread(osp.join(folder_dir, 'label.tif'))[12:, 27:, :]
    original_mask = np.ones((original_labels.shape[0], original_labels.shape[1]), dtype=bool)
    # 这里honghu的原始数据是float32
    image1_rad = image_hsi_rad[:, :, :]
    image1_labels = original_labels

    # 原始大图的尺寸
    if dataset == 'HongHu':
        height, width = 928, 448
        num_class = 23
        fold_file = 'WHU-Hi-HongHu'
        band = 270
    elif dataset == 'LongKou':
        height, width = 544, 384
        num_class = 10
        fold_file = 'WHU-Hi-LongKou'
        band = 270
    elif dataset == 'HanChuan':
        height, width = 1216, 288
        num_class = 17
        fold_file = 'WHU-Hi-HanChuan'
        band = 274
    elif dataset == 'Qingyun':
        height, width = 864, 1344
        num_class = 7
        fold_file = 'QUH-Qingyun'
        band = 176
    elif dataset == 'Tangdaowan':
        height, width = 1728, 832
        num_class = 19
        fold_file = 'QUH-Tangdaowan'
        band = 176
    elif dataset == 'Pingan':
        height, width = 1230, 1000
        num_class = 10
        fold_file = 'QUH-Pingan'
        band = 176
    patch_size = 32

    # if is_training:
    #     scale_num = round(round(number * (1475 / 115), 1))  # 一个块内有12.82个超像素
    # else:
    #     scale_num = round(round(number * (2673 / 290), 1))

    # if is_training:
    #     scale_num = round(round(number * (3), 1))  # 一个块内有4个超像素
    # else:
    #     scale_num = round(round(number * (3), 1))

    scale_num = number

    create_splits(fold_file,
        loc='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch'.format(fold_file),
        size_chips=32,
        rad=image1_rad,
        labels=image1_labels,
        mask=original_mask, rate=rate, Horizon=False, Vertically=False, Transpose=False, save_name=False)     # 生成未预处理的小图

    # 定义文件路径
    data_dir = data_dir
    file_txt = file_txt
    label_dir = label_dir

    # 读取训练小块文件名
    with open(file_txt, 'r') as f:
        patches = f.read().splitlines()

    # 初始化大图和掩码
    large_image = np.zeros((height, width, band))  # 270是光谱通道数
    if dataset == 'Qingyun' or dataset == 'Tangdaowan' or dataset == 'Pingan':
        large_label = np.zeros((height, width))
    else:
        large_label = np.zeros((height, width, 3))
    labels = np.zeros((height, width))
    mask = np.zeros((height, width), dtype=bool)

    # 将训练小块放置在大图的对应位置
    for patch_name in patches:
        patch_path = os.path.join(data_dir, patch_name + '.npy')
        label_path = os.path.join(label_dir, patch_name + '.tif')

        patch_data = np.load(patch_path)
        label_data = io.imread(label_path)

        # print(label_data.shape)(32, 32, 3)

        # 从文件名中提取位置
        parts = patch_name.split('_')
        row = int(parts[1])
        col = int(parts[2])
        # print(row)
        # print(col)
        # 放置小块数据
        x = row
        y = col

        # 检查切片形状是否正确
        if (x + patch_size <= height) and (y + patch_size <= width):

            if dataset == 'Qingyun' or dataset == 'Tangdaowan' or dataset == 'Pingan':
                large_image[x:x + patch_size, y:y + patch_size, :] = patch_data
                label_data = label_data[:, :]
                large_label[x:x + patch_size, y:y + patch_size] = label_data
                label_data = label_data
            else:
                large_image[x:x + patch_size, y:y + patch_size, :] = patch_data
                label_data = label_data[:, :, :]
                large_label[x:x + patch_size, y:y + patch_size, :] = label_data
                label_data = encode_segmap(label_data, dataset)
            labels[x:x + patch_size, y:y + patch_size] = label_data
            mask[x:x + patch_size, y:y + patch_size] = True
            print('loaded')
        else:
            print(f"Skipping patch {patch_name} due to size mismatch.")

    # cv2.imshow('Large Label', large_label.astype(np.uint8)[:, :, [2, 1, 0]])
    # cv2.waitKey(0)
    # save_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\helpers\{}.png'.format(is_training)  # 你希望保存的文件路径和名称
    # cv2.imwrite(save_path, large_label.astype(np.uint8)[:, :, [2, 1, 0]])
    # cv2.destroyAllWindows()
    # print(labels)
    print('done')

    # 这里np.float32的作用具有把honghu数据约束于原格式的作用（其原格式即为np.float32）
    large_image = large_image.astype(np.float32)
    data = large_image
    train_gt = labels
    create_splits(fold_file, loc='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch'.format(fold_file), size_chips=32, rad=large_image, labels=large_label.astype(np.uint8),
                  mask=mask, rate=rate, Horizon=False, Vertically=False, Transpose=False, save_name=True, is_training=is_training)  # 保存数据预处理的原图和labels
    ##################################################################################################################
    if is_training:
        class_num = num_class
        ls = LDA_SLIC(data, train_gt, class_num - 1, mask, fold_file, rate)
        ls.simple_superpixel(is_training, scale_num=scale_num, Horizon=False, Vertically=False, Transpose=False, save_pixelnodes_feature=save_pixelnodes_feature)   # 保存原图Q和A
        print('############## Original segments aug_Q,Asandimg have been saved ##############')
    else:
        class_num = num_class
        ls = LDA_SLIC(data, train_gt, class_num - 1, mask, fold_file, rate)
        ls.simple_superpixel(is_training, scale_num=scale_num, Horizon=False, Vertically=False, Transpose=False, save_pixelnodes_feature=save_pixelnodes_feature)  # 保存test的Q和A
        print('############## Val segments aug_Q,Asandimg have been saved ##############')
    ##################################################################################################################
    if is_training:
        data_Horizon, train_gt_Horizon = augs_Horizon(data, train_gt)
        _, large_label_Horizon = augs_Horizon(data, large_label)
        ##############################
        # cv2.imshow('large_label_Horizon', large_label_Horizon.astype(np.uint8)[:, :, [2, 1, 0]])
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # save_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\helpers\Horizon.png'  # 你希望保存的文件路径和名称
        # cv2.imwrite(save_path, large_label_Horizon.astype(np.uint8)[:, :, [2, 1, 0]])
        ##############################
        _, mask_Horizon = augs_Horizon(data, mask.astype(np.uint8))
        mask_Horizon = mask_Horizon.astype(bool)
        create_splits(fold_file, loc='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch'.format(fold_file), size_chips=32, rad=data_Horizon, labels=large_label_Horizon,
                      mask=mask_Horizon, rate=rate, Horizon=True, Vertically=False, Transpose=False, save_name=True)  # 这是保存增强的原图
        class_num = num_class
        ls = LDA_SLIC(data_Horizon, train_gt_Horizon, class_num - 1, mask_Horizon, fold_file, rate)
        ls.simple_superpixel(is_training, scale_num=scale_num, Horizon=True, Vertically=False, Transpose=False, save_pixelnodes_feature=save_pixelnodes_feature)
        ##############################################################################################################
        data_Vertically, train_gt_Vertically = augs_Vertically(data, train_gt)
        _, large_label_Vertically = augs_Vertically(data, large_label)
        ##############################
        # cv2.imshow('large_label_Vertically', large_label_Vertically.astype(np.uint8)[:, :, [2, 1, 0]])
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # save_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\helpers\Vertically.png'  # 你希望保存的文件路径和名称
        # cv2.imwrite(save_path, large_label_Vertically.astype(np.uint8)[:, :, [2, 1, 0]])
        ##############################
        _, mask_Vertically = augs_Vertically(data_Vertically, mask.astype(np.uint8))
        mask_Vertically = mask_Vertically.astype(bool)
        create_splits(fold_file, loc='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch'.format(fold_file), size_chips=32, rad=data_Vertically, labels=large_label_Vertically,
                      mask=mask_Vertically, rate=rate, Horizon=False, Vertically=True, Transpose=False, save_name=True)  # 这是保存增强的原图
        class_num = num_class
        ls = LDA_SLIC(data_Vertically, train_gt_Vertically, class_num - 1, mask_Vertically, fold_file, rate)
        ls.simple_superpixel(is_training, scale_num=scale_num, Horizon=False, Vertically=True, Transpose=False, save_pixelnodes_feature=save_pixelnodes_feature)
        ##############################################################################################################
        data_Transpose, train_gt_Transpose = augs_Transpose(data, train_gt)
        _, large_label_Transpose = augs_Transpose(data, large_label)
        ##############################
        # cv2.imshow('large_label_Transpose', large_label_Transpose.astype(np.uint8)[:, :, [2, 1, 0]])
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # save_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\helpers\Transpose.png'  # 你希望保存的文件路径和名称
        # cv2.imwrite(save_path, large_label_Transpose.astype(np.uint8)[:, :, [2, 1, 0]])
        ##############################
        _, mask_Transpose = augs_Transpose(data_Transpose, mask.astype(np.uint8))
        mask_Transpose = mask_Transpose.astype(bool)
        create_splits(fold_file, loc='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch'.format(fold_file), size_chips=32, rad=data_Transpose, labels=large_label_Transpose,
                      mask=mask_Transpose, rate=rate, Horizon=False, Vertically=False, Transpose=True, save_name=True)  # 这是保存增强的原图
        class_num = num_class
        ls = LDA_SLIC(data_Transpose, train_gt_Transpose, class_num - 1, mask_Transpose, fold_file, rate)
        ls.simple_superpixel(is_training, scale_num=scale_num, Horizon=False, Vertically=False, Transpose=True, save_pixelnodes_feature=save_pixelnodes_feature)
        print('############## Train segments aug_Q,Asandimg  have been saved ##############')
        ##############################################################################################################
    # # 进行超像素分割，仅在非零区域
    # n_segments = int(19)  # scale = 25
    # print('start making slic')
    # segments = slic(img_as_float(large_image), n_segments=n_segments, compactness=10, sigma=1, mask=mask)
    # print('stop making slic')
    #
    # # 可视化结果
    # plt.imshow(segments)
    # plt.show()
    #
    # # 保存分割结果
    # np.save('superpixel_segments.npy', segments)



if __name__ == "__main__":
    # clean_the_folds = True
    clean_the_folds = False  # 仅在要进行生成整个预测图时使用，用于增加全背景块的分割。先用True再用False（先把整图的分割完成，那么背景块的就有了，再覆盖正经训+测的，以防止数据泄露）

    # save_pixelnodes_feature = True  # GiG时使用
    save_pixelnodes_feature = False  # 所提模型使用

    dataset = 'HongHu'
    # dataset = 'LongKou'
    # dataset = 'HanChuan'
    # dataset = 'Qingyun'
    # dataset = 'Tangdaowan'
    # dataset = 'Pingan'

    # rate = 0.05
    # rate = 0.10
    # rate = 0.15
    # rate = 0.20
    # rate = 0.25
    rate = 0.30
    # rate = 0.35
    # rate = 0.40

    # scale = '4'
    # scale = '4'
    # scale = '11'
    # scale = '15'
    # scale = '20'
    scale = '25'
    # scale = '30'
    # scale = '40'
    # scale = '50'

    if dataset == 'HongHu':
        bands = 270
        num_class = 23
        fold_file = 'WHU-Hi-HongHu'
    elif dataset == 'LongKou':
        bands = 270
        num_class = 10
        fold_file = 'WHU-Hi-LongKou'
    elif dataset == 'HanChuan':
        bands = 274
        num_class = 17
        fold_file = 'WHU-Hi-HanChuan'
    elif dataset == 'Qingyun':
        bands = 176
        num_class = 7
        fold_file = 'QUH-Qingyun'
    elif dataset == 'Tangdaowan':
        bands = 176
        fold_file = 'QUH-Tangdaowan'
    elif dataset == 'Pingan':
        bands = 176
        fold_file = 'QUH-Pingan'


    def load_superpixel_data(path_imgs, names_imgs, path_labels, number, is_training, device='cuda'):
        make_aug_superpixels_batches(path_imgs, names_imgs, path_labels, rate, number, is_training=is_training, dataset=dataset, save_pixelnodes_feature=save_pixelnodes_feature)

    # 文件夹路径
    folders = [
        r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//img".format(fold_file, int(rate * 100)),
        r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//labels".format(fold_file, int(rate * 100)),
        r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_edge_index".format(fold_file, int(rate * 100), scale),
        r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_graph_list".format(fold_file, int(rate * 100), scale),
        r"//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//{}_segments_patch".format(fold_file, int(rate * 100), scale),
    ]

    with open('//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//{}percent_train_aug1.txt'.format(fold_file, int(rate * 100)), 'w') as f:
        pass  # pass 表示什么也不做，即清空文件
    print(f"文件 '{int(rate * 100)}percent_train_aug1.txt' 已成功清空。")

    # 清空文件夹
    if clean_the_folds:
        for folder in folders:
            if os.path.exists(folder):
                # 删除文件夹内容
                for filename in os.listdir(folder):
                    file_path = os.path.join(folder, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)  # 删除文件或符号链接
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)  # 删除子文件夹
                    except Exception as e:
                        print(f"Failed to delete {file_path}. Reason: {e}")
            else:
                print(f"The folder {folder} does not exist.")

    train_path_imgs = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//img'.format(
        fold_file, int(rate * 100))  # img文件是未预处理过的
    train_names_imgs = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//NEW_seed10_{}_train.txt'.format(
        fold_file, int(rate * 100), int(rate * 100))
    train_path_labels = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//labels'.format(
        fold_file, int(rate * 100))

    with open(train_names_imgs, 'r', encoding='utf-8') as v:
        lines = [line for line in v if line.strip()]  # strip() 去除空白字符，空行变成 ''
    number_train = len(lines)
    print(f"train_txt文件中共有 {number_train} 行。")

    load_superpixel_data(train_path_imgs, train_names_imgs, train_path_labels, number_train*int(scale), is_training=True)

    print('The training set has done')

    val_path_imgs = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//img'.format(
        fold_file, int(rate * 100))
    if clean_the_folds:
        val_names_imgs = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//seed_10_25_whole_test.txt'.format(
            fold_file, int(rate * 100), int(rate * 100))   # 这个是为了生成全背景块的分割结果，且仅在需要生成整图的时候使用
    else:
        val_names_imgs = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//NEW_seed10_{}_test.txt'.format(
            fold_file, int(rate * 100), int(rate * 100))
    val_path_labels = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//superpixels//{}%//labels'.format(
        fold_file, int(rate * 100))

    with open(val_names_imgs, 'r', encoding='utf-8') as v:
        lines = [line for line in v if line.strip()]  # strip() 去除空白字符，空行变成 ''
    number_test = len(lines)
    print(f"test_txt文件中共有 {number_test} 行。")

    load_superpixel_data(val_path_imgs, val_names_imgs, val_path_labels, number_test*int(scale), is_training=False)

    print('The test set has done')

    # 接下来是调整训练的三种不同增强的Q和A的行数保持能放到一个batch中。test的不需要调整，因为它没有增强，最大值在分割函数中已经求过了
    ############# Regular the Q ##############
    # folder_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\{}\Image32_step_patch\superpixels\{}%\{}_superpixels_Q'.format(fold_file, int(rate * 100), scale)
    # txt_file_path = r'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\{}\Image32_step_patch\\{}percent_train_aug1.txt'.format(fold_file, int(rate * 100))
    # with open(txt_file_path, 'r') as f:
    #     matrix_names = [line.strip() for line in f.readlines()]
    # max_columns = 0
    # for name in matrix_names:
    #     matrix_path = os.path.join(folder_path, name + '.npy')
    #     matrix = np.load(matrix_path)
    #     if matrix.shape[1] > max_columns:
    #         max_columns = matrix.shape[1]
    # for name in matrix_names:
    #     matrix_path = os.path.join(folder_path, name + '.npy')
    #     matrix = np.load(matrix_path)
    #     if matrix.shape[1] < max_columns:
    #         # 计算需要补的列数
    #         pad_width = max_columns - matrix.shape[1]
    #         # 用0填充列
    #         padded_matrix = np.pad(matrix, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
    #         # 保存补列后的矩阵
    #         np.save(matrix_path, padded_matrix)
    # print("All Q matrices have been padded to the maximum column size.")

    ############## Regular the A ##############
    # folderA_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\{}\Image32_step_patch\superpixels\{}%\{}_superpixels_A'.format(fold_file, int(rate * 100), scale)
    # txt_file_path = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\{}\Image32_step_patch\\{}percent_train_aug1.txt'.format(fold_file, int(rate * 100))
    #
    # with open(txt_file_path, 'r') as f:
    #     matrix_names = [line.strip() for line in f.readlines()]
    # max_size = 0
    # for name in matrix_names:
    #     matrix_path = os.path.join(folderA_path, name + '.npy')
    #     matrix = np.load(matrix_path)
    #     if matrix.shape[0] > max_size:
    #         max_size = matrix.shape[0]
    # for name in matrix_names:
    #     matrix_path = os.path.join(folderA_path, name + '.npy')
    #     matrix = np.load(matrix_path)
    #     if matrix.shape[0] < max_size:
    #         pad_size = max_size - matrix.shape[0]
    #         padded_matrix = np.pad(matrix, ((0, pad_size), (0, pad_size)), mode='constant', constant_values=0)
    #         np.save(matrix_path, padded_matrix)
    # print("All A matrices have been padded to the maximum column size.")