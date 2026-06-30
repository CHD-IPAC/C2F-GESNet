#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 16 06:00:09 2019

@author: aneesh
"""

import torch.nn.functional as F
import sys
import os
import torch
import torch.nn as nn
from einops import rearrange, repeat, reduce
import math
from functools import partial
from timm.models.layers import trunc_normal_, DropPath, to_2tuple
import numpy as np
from .models_mamba import VisionMamba
from .vmamba import VSSBlock
from .no_dilated_overlock import DynamicConvBlock
import random
from torch_geometric.utils import to_dense_batch
from torch_geometric import nn as gnn

print(torch.__version__)

nonlinearity = partial(F.relu, inplace=True)

use_sync_bn = False


# 此为图中的FFN，不改变通道数和图像大小
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.dw = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        # self.linear_0 = nn.Linear(1024, 512)
        self.act = act_layer()
        # self.linear_1 = nn.Linear(512, 1024)
        self.fc2 = nn.Conv2d(hidden_features, in_features, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        # b, c, h, w = x.shape
        # x = x.reshape(b, c, -1)
        x = self.fc1(x)
        x = self.dw(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        # x = x.reshape(b, c, h, w)
        x = self.drop(x)
        return x


class PMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features if hidden_features < in_features else in_features
        self.in_features = in_features
        self.hidden_features = hidden_features
        # self.fc1 = nn.Conv2d(in_features, hidden_features, 1, groups=hidden_features)       # bias=True
        ####################################
        self.mlp_DWfc_3x3 = nn.Sequential()
        self.mlp_DWfc_3x3.add_module('DWfc',  nn.Conv2d(in_channels=in_features, out_channels=hidden_features,
                                                        kernel_size=1, stride=1, padding=0, groups=hidden_features))
        self.mlp_DWfc_3x3.add_module('conv2', nn.Conv2d(in_channels=hidden_features, out_channels=hidden_features,
                                                        kernel_size=3, stride=1, padding=1, groups=hidden_features))
        ####################################
        # groups=hidden_features
        # self.conv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, groups=hidden_features, bias=True)
        self.act = act_layer()
        # self.act = nn.Sequential(nn.GELU(), GRNwithNCWH(hidden_features, use_bias=True))
        self.DWfc = nn.Conv2d(hidden_features, out_features, 1, groups=hidden_features)  # bias=True
        self.norm2 = nn.BatchNorm2d(out_features)
        layer_scale_init_value = 1e-2
        self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones(out_features), requires_grad=True)

    def forward(self, x):
        x = self.norm2(x)
        x = self.mlp_DWfc_3x3(x)
        x = self.act(x)
        x = self.DWfc(x)
        # x = self.norm2(x)
        x = self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * x

        return x


def pairwise_cos_sim(x1: torch.Tensor, x2: torch.Tensor):
    """
    计算每个类别中心与所有像素点之间的余弦距离（弧度）

    :param x1: [B, M, D]  类别中心，M个类别，每个类别D维
    :param x2: [B, N, D]  像素点特征，N个像素点，每个D维
    :return:    [B, M, N]  余弦距离（弧度），M类 vs. N像素点
    """
    # x1 = F.normalize(x1, dim=-1)
    # x2 = F.normalize(x2, dim=-1)
    # 计算点积 [B, M, D] x [B, D, N] -> [B, M, N]
    dot_products = torch.matmul(x1, x2.transpose(-2, -1))

    # 计算范数
    x1_norms = torch.norm(x1, p=2, dim=-1, keepdim=True)  # [B, M, 1]
    x2_norms = torch.norm(x2, p=2, dim=-1, keepdim=True)  # [B, N, 1]

    # 避免除零
    norm_products = x1_norms * x2_norms.transpose(-2, -1)  # [B, M, N]
    cosine_similarity = dot_products / (norm_products + 1e-10)  # [B, M, N]

    # 限制数值范围，防止 arccos 计算错误
    cosine_similarity_clamped = torch.clamp(cosine_similarity, -1.0 + 1e-6, 1.0 - 1e-6)

    # 计算余弦距离（弧度）
    # cosine_distance = torch.arccos(cosine_similarity_clamped)  # [B, M, N]

    return cosine_similarity_clamped


def group_and_pad_by_cluster_sort_exact(x, sim_max_idx, M):
    """
    完全等价于原 group_and_pad_by_cluster：
    - cluster 内顺序一致
    - padding 结果一致
    - 可逆
    """

    B, C, N = x.shape
    device = x.device

    # ---- flatten ----
    x_flat = x.permute(0, 2, 1).reshape(-1, C)   # [B*N, C]
    idx_flat = sim_max_idx.reshape(-1)           # [B*N]

    flat_index = torch.arange(B * N, device=device)

    # ---- composite key: (cluster_id, flat_index) ----
    # 保证 cluster 分组 + 原始顺序
    sort_key = idx_flat * (B * N) + flat_index

    perm = torch.argsort(sort_key)
    x_sorted = x_flat[perm]
    sorted_cluster = idx_flat[perm]

    # ---- cluster lengths ----
    lengths = torch.bincount(sorted_cluster, minlength=M)
    max_len = lengths.max().item()

    # ---- split & pad（顺序严格一致）----
    padded = []
    ptr = 0
    for m in range(M):
        l = lengths[m]
        group = x_sorted[ptr:ptr + l] if l > 0 else torch.empty(0, C, device=device)
        ptr += l

        if l < max_len:
            pad = torch.zeros(max_len - l, C, device=device)
            group = torch.cat([group, pad], dim=0)

        padded.append(group.unsqueeze(0))

    padded_group = torch.cat(padded, dim=0)  # [M, max_len, C]

    # ---- inverse permutation ----
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), device=device)

    return padded_group, lengths, perm, inv_perm


def restore_from_group_sort(grouped_features, lengths, inv_perm, B, C, N):
    """
    grouped_features: [M, max_len, C] (processed)
    lengths: [M]
    inv_perm: [B*N]
    """

    # ---- remove padding ----
    flat_list = []
    for m in range(len(lengths)):
        l = lengths[m]
        if l > 0:
            flat_list.append(grouped_features[m, :l])

    x_sorted = torch.cat(flat_list, dim=0)  # [B*N, C]

    # ---- inverse sort ----
    x_flat = x_sorted[inv_perm]

    # ---- reshape ----
    x = x_flat.view(B, N, C).permute(0, 2, 1)

    return x


class Cluster(nn.Module):
    def __init__(self, dim):
        """

        :param dim:  channel nubmer
        :param out_dim: channel nubmer
        :param proposal_w: the sqrt(proposals) value, we can also set a different value
        :param proposal_h: the sqrt(proposals) value, we can also set a different value
        :param fold_w: the sqrt(number of regions) value, we can also set a different value
        :param fold_h: the sqrt(number of regions) value, we can also set a different value
        :param heads:  heads number in context cluster
        :param head_dim: dimension of each head in context cluster
        """
        super().__init__()
        # self.head_dim = head_dim
        # self.f = nn.Conv2d(dim, dim, kernel_size=1)  # 是否可以改为DWC？
        # self.proj = nn.Conv2d(dim, out_dim, kernel_size=1)  # 是否可以改为DWC？
        # self.c = nn.Linear(dim, dim)
        self.sim_alpha = nn.Parameter(torch.ones(1))
        self.sim_beta = nn.Parameter(torch.zeros(1))
        # self.centers_proposal = nn.AdaptiveAvgPool2d((proposal_w, proposal_h))
        self.vim = VisionMamba(depth=1, embed_dim=dim, d_state=16, if_abs_pos_embed=False,
                    if_bidirectional=False, if_cls_token=False)  # 在这里，我们借用了vim实现，但去除其双向扫描（当然你也可以直接使用你所安装的mamba，参数保持一致即可）。

    def forward(self, x, class_center):  # [b,c,w,h]这是已经经过patch_embed的，然后w和h都代表有几个小window
        class_center = class_center[1:, :]
        b, c, w, h = x.shape
        # x = self.f(x)
        x = rearrange(x, "b c w h -> 1 c (b w h)")
        # b, c, w, h = x.shape   # 也完全可以不设f1与f2
        # 那么就有C_W*C_H个聚类中心,这个centers是通过把x进行空间上划分为C_W*C_H小块，然后每个小块中进行avgpooling得到的
        # num_classes, _ = class_center.shape  # num_classes, c
        # centers = self.centers_proposal(x)  # [b,c,C_W,C_H], we set M = C_W*C_H and N = w*h      # 对这4个小块进行pooling形成聚类中心，所以这个聚类中心的形状为（b,c,proposal_w, proposal_h）
        # value_centers = rearrange(self.centers_proposal(value), 'b c w h -> b (w h) c')  # [b,C_W*C_H,c]
        # value_centers = self.c(class_center)
        class_center = rearrange(class_center, "n c -> 1 n c")
        # value_centers = rearrange(value_centers, "n c -> 1 n c")
        # b, c, ww, hh = centers.shape

        # 是否应该加torch.sigmoid（因为pairwise_cos_sim计算的是-1到1的相似度值）
        # 是否应该加self.sim_beta和self.sim_alpha
        sim = self.sim_beta + self.sim_alpha * pairwise_cos_sim(
                class_center,  # 这里-1是有多少个聚类中心
                x.permute(0, 2, 1)  # 这里-1是有多少个像素点
            )
        # [B,M,N]   M是有多少个聚类中心，N是有多少个像素点。  每个中心对每个像素点的相似度   这里的相似度是用self.attention构造的，不是余弦相似度吗？
        # we use mask to sololy assign each point to one center
        sim_max, sim_max_idx = sim.max(dim=1, keepdim=True)   # sim_max形状 [B, 1, N]，表示 N 个像素点分别在某个聚类中心上具有最大相似度的具体值   sim_max_idx形状 [B, 1, N]，表示 N 个像素点在哪个 M 维度的索引最大，即像素点被分配到哪个聚类中心
        padded_group, lengths, perm, inv_perm = group_and_pad_by_cluster_sort_exact(x, sim_max_idx.squeeze(1), sim.shape[1])   # 在每个cluster的末尾补0
        # padded_batch, length_per_group, idx_record = group_and_pad_by_cluster(x, sim_max_idx, sim.shape[1])
        # print(torch.equal(padded_group, padded_batch))   True

        padded_batch = self.vim(padded_group)

        # x = restore_from_group(padded_batch, length_per_group, idx_record, B=1, C=c, N=x.shape[-1])

        x = restore_from_group_sort(padded_batch, lengths, inv_perm, B=1, C=c, N=x.shape[-1])
        # print(torch.equal(x, x1))  True

        # mask = torch.zeros_like(sim)  # binary #[B,M,N]
        # mask.scatter_(1, sim_max_idx, 1.)  # 为之后相乘做准备

        # eg：mask =
        # [
        #     [[0, 0, 0, 0, 0],  # 第1个聚类中心（没有像素点归属于它）
        #      [1, 0, 0, 1, 0],  # 第2个聚类中心（像素点 0 和 3 归属于它）
        #      [0, 1, 1, 0, 1]]  # 第3个聚类中心（像素点 1, 2, 4 归属于它）
        # ]

        # sim = sim * mask  # 只保留每个像素点对应的聚类中心的相似度，其他清零。
        # value2 = value.permute(0, 2, 1)

        # aggregate step, out shape [B,M,D]

        # out = ((value2.unsqueeze(dim=1) * sim.unsqueeze(dim=-1)).sum(dim=2) + value_centers) / (
        #             sim.sum(dim=-1, keepdim=True) + 1.0)  # [B,M,D]  这个就是呢个公式，完成聚合的特征

        # if self.return_center:
        #     out = rearrange(out, "b (w h) c -> b c w h", w=w)
        # else:
            # dispatch step, return to each point in a cluster
            # out = (out.unsqueeze(dim=2) * sim.unsqueeze(dim=-1)).sum(dim=1)  # [B,N,D]  通过相似度还原回每个像素点
            # B, _, _ = out.shape
            # out = rearrange(out, "1 (b w h) c -> b c w h", b=b*self.heads, w=w)

        # if self.fold_w > 1 and self.fold_h > 1:
            # recover the splited regions back to big feature maps if use the region partition.
            # out = rearrange(out, "(b f1 f2) c w h -> b c (f1 w) (f2 h)", f1=self.fold_w, f2=self.fold_h)
        out = rearrange(x, "B c (b w h) -> (B b) c w h", b=b, w=w)
        # out = self.proj(out)
        return out


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class Cluster_and_Mamba_Block(nn.Module):
    def __init__(self, dim, mlp_ratio=0.5, drop=0., act_layer=nn.GELU):
        super().__init__()
        self.attn = Cluster(dim)
        self.norm1 = nn.BatchNorm2d(dim)
        # self.norm1 = LayerNorm(dim, eps=1e-6, data_format='channels_first')  # 收敛更慢
        # self.attn = VisionMamba(depth=1, embed_dim=dim, d_state=16, if_abs_pos_embed=False, if_bimamba=False, if_bidirectional=False, if_cls_token=False, use_middle_cls_token=False)  # nn.Identity()简单地将输入返回作为输出
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = PMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)  # 这才是真正的FFN
        # self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        # self.mlp = SpaMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)  # torch.ones((dim))这个操作将创建一个长度为 dim 的张量，其中的所有元素都是 1

        # self.norm2 = nn.BatchNorm2d(dim)
        # self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)

    def forward(self, x, classescenters):
        # B, C, H, W = x.shape
        # x = x + self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.norm1(self.attn(x, self.liner(classescenters)))
        x = x + self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.norm1(self.attn(x, classescenters))
        # x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.norm1(self.attn(x.view(B, C, -1).permute(0, 2, 1)).permute(0, 2, 1).view(B, C, H, W)))  # 尽管只有三个维度，但形状为 [channels, 1, 1] 的张量会被扩展为 [1, channels, 1, 1]
        x = x + self.mlp(x)
        # x = x + self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x))
        # out = self.c_shuffle(out)
        # x = self.HORBlock(x)
        return x


class GraphAttentionLayer(nn.Module):
    # LeakyReLU激活函数的负斜率
    # GAT(nfeat=128, nhid=30, adj=self.A, nout=64, dropout=0.4, nheads=4, alpha=0.2)
    # self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True)
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.alpha = alpha
        self.in_features = in_features
        self.out_features = out_features
        self.concat = concat
        # 用于将输入特征线性变换到输出特征空间
        self.W = nn.Parameter(torch.empty(size=(1, in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)  # 初始化，让权重初始值的方差保持一致
        self.a = nn.Parameter(torch.empty(size=(1, 1, 2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    # （32, 20, c1）, torch.Size([32, 20, 20])
    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W)  # h.shape: (b, N, in_features), Wh.shape: (b, N, out_features)
        a_input = self._prepare_attentional_mechanism_input(Wh)
        # print(a_input.shape)   # torch.Size([32, 20, 20, 128])
        # 对a_input的各通道中各像素的内部像素的一个线性组合相加，再放到第j行第i列，所以e[i, j] 表示超像素 i 和超像素 j 之间的注意力系数
        # （实际上就是超像素之间用线性相加来求出的注意力，这个线性相加的系数是可学习的），但不是超像素的线性相加，而是两两超像素通道特征的线性相加。
        # [2.0, 2.1, 1.0, 1.1],其中[2.0, 2.1]是超像素1，[1.0, 1.1]是超像素2，那么这二者之间的注意力是：2.0*a1+2.1*a2+..+1.1*a3
        # 这个a的形状决定了对任何两两超像素的注意力计算都是一样的，相比于self-attn，无法自适应
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(3))
        # print(e.shape) torch.Size([196, 196])
        zero_vec = -9e15*torch.ones_like(e)   # 这是不考虑自身节点
        # zero_vec = torch.ones_like(e)  # 这是考虑自身节点
        # 如果 adj[i, j] > 0，则 attention[i, j] = e[i, j]，若=0则是 = zero_vec[i, j] = -9e15
        attention = torch.where(adj > 0, e, zero_vec)
        # print(attention.shape)  torch.Size([32, 20, 20])
        attention = F.softmax(attention, dim=2)
        attention = F.dropout(attention, self.dropout, training=self.training)
        # print(attention.shape)
        h_prime = torch.matmul(attention, Wh)   # 利用attention来让各个节点加权相加，所有超像素依次加权形成逐个超像素

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        N = Wh.size()[1]  # number of nodes
        Wh_repeated_in_chunks = Wh.repeat_interleave(N, dim=1)   # 每个节点按顺序在行方向上重复N次
        Wh_repeated_alternating = Wh.repeat(1, N, 1)  # 所有节点一起在行方向上重复N次，1表示列不变
        # print(Wh_repeated_alternating.shape)   torch.Size([38416, 30])
        all_combinations_matrix = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=2)
        return all_combinations_matrix.view(-1, N, N, 2 * self.out_features)

    def __repr__(self):  # 用于打印的一个调试
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


class TransformerStyleGATLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.0, alpha=0.2, concat=True):
        super(TransformerStyleGATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.concat = concat
        self.dropout = dropout
        self.alpha = alpha

        # Query, Key, Value projection layers
        self.W_Q = nn.Linear(in_features, out_features, bias=False)
        self.W_K = nn.Linear(in_features, out_features, bias=False)
        self.W_V = nn.Linear(in_features, out_features, bias=False)

        self.scale = math.sqrt(out_features)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        # h: [B, N, in_features], adj: [B, N, N]
        Q = self.W_Q(h)  # [B, N, out_features]
        K = self.W_K(h)  # [B, N, out_features]
        V = self.W_V(h)  # [B, N, out_features]

        # attention scores: Q @ K^T
        # 计算注意力的时候，GAT是：[2.0, 2.1, 1.0, 1.1],其中[2.0, 2.1]是超像素1，[1.0, 1.1]是超像素2，那么这二者之间的注意力是：2.0*a1+2.1*a2+1.0*a3+1.1*a4
        # self-attn可以避免这种“所有超像素之间全用一样的计算系数”的做法，因为权重是由数据驱动的。（GAT生成的注意力是不对称的，因为超像素换位后，a中的权重并没有换位）
        attn_scores = torch.matmul(Q, K.transpose(-1, -2))  # [B, N, N]
        attn_scores = self.leakyrelu(attn_scores / self.scale)              # scaled dot-product

        # 屏蔽非邻居（可选：是否包括自身邻居？）
        # mask = (adj > 0)
        zero_vec = -9e15 * torch.ones_like(attn_scores)  # 这是不考虑自身节点
        attention = torch.where(adj > 0, attn_scores, zero_vec)   # 加上这个之后，loss从nan已正常
        # attn_scores = attn_scores.masked_fill(~mask, float('-inf'))   可能是这个导致的nan，用-torch.finfo(dots.dtype).max可能可以规避

        # softmax + dropout
        attention = F.softmax(attention, dim=-1)          # [B, N, N]
        attention = F.dropout(attention, self.dropout, training=self.training)

        # 聚合邻居特征
        h_prime = torch.matmul(attention, V)                # [B, N, out_features]

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime


class TransformerStyleGAT(nn.Module):
    def __init__(self, nfeat, nhid, nout, dropout, alpha, nheads):
        """Dense version of GAT."""
        super(TransformerStyleGAT, self).__init__()
        self.dropout = dropout
        # GAT(nfeat=128, nhid=30, adj=self.A, nout=64, dropout=0.4, nheads=4, alpha=0.2)
        self.attentions = [TransformerStyleGATLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in range(nheads)]
        # self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in range(nheads)]
        # 以下两行是为了把self.attentions的内部层拿出来登记一下，在todevice的时候能一起移动
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        self.out_att = TransformerStyleGATLayer(nhid * nheads, nout, dropout=dropout, alpha=alpha, concat=False)
        # self.out_att = GraphAttentionLayer(nhid * nheads, nout, dropout=dropout, alpha=alpha, concat=False)
        self.ln_0 = gnn.LayerNorm(nfeat)
        self.ln_1 = gnn.LayerNorm(nhid * nheads)

    def forward(self, x, adj):
        # H = superpixels_flatten  superpixels_flatten就是各个超像素的各个通道的值
        x = F.dropout(x, self.dropout, training=self.training)
        # self.adj是各个超像素之间的距离对称矩阵
        x = torch.cat([att(self.ln_0(x), adj) for att in self.attentions], dim=1)  # 每个头生成的输出 out会有所不同，因为它们的权重和注意力系数是独立学习的。
        # print(x.shape)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(self.ln_1(x), adj))
        return x


class self_Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads

        # get qkv tuple:([b,n,head_num*head_dim],[...],[...])
        # 使用一个全连接层 to_qkv 将输入三个子空间中(就是和w相乘)。
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        # split q,k,v from [b,n,head_num*head_dim] -> [b,head_num,n,head_dim]
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)

        # # 对 Q 和 K 在 head_dim 维度做 L2 归一化
        # q = F.normalize(q, dim=-1)
        # k = F.normalize(k, dim=-1)
        #
        # # 余弦相似度注意力
        # dots = torch.einsum('bhid,bhjd->bhij', q, k)

        # transpose(k) * q / sqrt(head_dim) -> [b,head_num,n,n]
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        mask_value = -torch.finfo(dots.dtype).max  # 负无穷（dtype下能表示的最小值）

        # mask value: -inf
        if mask is not None:
            mask = mask.unsqueeze(1).bool()
            # 在序列的前面填充 1 个元素，后面不填充。填充值为True
            mask = F.pad(mask, (1, 0), value=True)    # 这个是为了让class_token默认可见，此处mask是[1150, 1, 164]
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask.unsqueeze(-1) * mask[:, :, None]  # 这是为了把mask的形状置为和dots一致， 即[1150, 1, 164, 164]
            dots.masked_fill_(~mask.cuda(), mask_value)  # ~mask.cuda()为取反，将dots中对应~mask.cuda()为True的地方置为负无穷。
            del mask

        # softmax normalization -> attention matrix
        attn = dots.softmax(dim=-1)
        # value * attention matrix -> output
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        # cat all output -> [b, n, head_num*head_dim]
        out = rearrange(out, 'b h n d -> b n (h d)')  # 即多头的concat
        out = self.to_out(out)
        return out


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


def window_partition(x, window_size):
    """
    Args:
        x: (B, C, H, W)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, C, window_size, window_size)
    """
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size, window_size)
    return windows


# def window_reverse(windows, window_size, H, W):   # 错误的！！！！！
#     """
#     Args:
#         windows: (num_windows*B, C, window_size, window_size)
#         window_size (int): Window size
#         H (int): Height of image
#         W (int): Width of image
#
#     Returns:
#         x: (B, C, H, W)
#     """
#     B = int(windows.shape[0] / (H * W / window_size / window_size))   # (H * W / window_size / window_size)是指有多少个小块
#     C = windows.shape[1]
#     x = windows.view(B, C, H // window_size, W // window_size, window_size, window_size)   # 错误的！！！！！
#     x = x.permute(0, 1, 2, 4, 3, 5).contiguous().view(B, C, H, W)
#     return x


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, C, window_size, window_size)
        window_size (int): Window size
        H (int): Original height
        W (int): Original width

    Returns:
        x: (B, C, H, W)
    """
    B = windows.shape[0] // (H // window_size * W // window_size)
    C = windows.shape[1]

    # 先恢复成分块结构
    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        C,
        window_size,
        window_size
    )

    # 对应 partition 的逆 permute
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()

    # 最后 reshape 回原图
    x = x.view(B, C, H, W)
    return x


class Attention_in_spectrum_window(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads

        self.trans_dims = nn.Conv2d(dim, self.num_heads*dim, 1)
        # self.trans_dims = nn.Conv2d(dim, dim, 1)

        # self.linear_0 = nn.Linear(64, 36)
        # self.linear_1 = nn.Linear(36, 64)

        self.linear_0 = nn.Conv2d(dim, dim, 3, padding=1)  # Memory K
        self.linear_1 = nn.Conv2d(dim, dim, 1)  # Memory K

        self.bn1 = nn.BatchNorm2d(dim)
        # self.bn2 = nn.BatchNorm2d(dim)

        self.proj = nn.Conv2d(self.num_heads*dim, dim, 1)   # 不能改为普通卷积
        # self.proj = nn.Conv2d(dim, dim, 1)

        # self.cls_token = nn.Parameter(torch.randn(1, 1, 32, 32))

    def forward(self, x, H, W):
        B, C, N = x.shape
        x = x.view(B, C, H, W)
        # x = x.permute(0, 2, 1)

        x = self.trans_dims(x).reshape(B, self.num_heads, C, H, W)  # (B, C, H, W)   在划分heads之前，这里不应为3*3，为简单的1*1更有说服力
        x = x.reshape(B*self.num_heads, C, H, W)
        # sqrt_head = math.sqrt(self.num_heads)
        # assert sqrt_head.is_integer(), f"head={self.num_heads} 的开方不是整数"
        # window_side_num = sqrt_head   # 一个边有多少个小块
        # # (B*num_windows, C, window_size，window_size)  num_windows denotes self.num_heads
        # x = window_partition(x, int(H/window_side_num))

        B_num_windows, C, window_size, window_size = x.shape
        # x = x + self.pos_2d
        # x = self.linear_00(x)
        # x = x.reshape(B_num_windows, C, window_size*window_size)
        # (-1, self.num_heads, window_size*window_size, C), qk
        # attn = self.linear_0(x).view(-1, self.num_heads, C, window_size*window_size).permute(0, 1, 3, 2).contiguous()
        # x = x.view(B_num_windows, C, -1).permute(0, 2, 1).contiguous()
        # x = x.permute(0, 2, 3, 1).contiguous()
        # attn = self.vim(x)  # (B_num_windows, window_size*window_size, C)
        # attn = self.VSSBlock(x).view(B_num_windows, -1, C)
        attn = self.bn1(self.linear_0(x))
        attn = attn.softmax(dim=1)
        # attn = attn / (1e-9 + attn.sum(dim=-1, keepdim=True))  # 把各像素逐像素位置的权重再施加上(逐窗口上逐通道）的权重,形状不变
        # attn = attn.view(-1, window_size, window_size, C).permute(0, 3, 1, 2)
        # attn = attn.softmax(dim=-2)  # torch.Size([320, 4, 256, 27])
        # _, _, HW = attn.shape
        # if shift_size > 0:  # almost mask

        fea = self.linear_1(attn).reshape(B, self.num_heads*C, H, W)
        # fea = self.linear_1(attn.reshape(B_num_windows, C, window_size, window_size))
        # fea = window_reverse(fea, int(H / window_side_num), H, W)  # (B, C, H, W)
        x = self.proj(fea)

        return x


# def channel_window_partition(x, window_size):
#     """
#     将光谱通道维度分割成多个窗口
#     Args:
#         x: (B, C, H, W)，其中 C 是光谱通道数
#         window_size (int): 每个窗口包含的光谱通道数
#
#     Returns:
#         windows: (num_windows*B, window_size, H * W)
#     """
#     B, C, H, W = x.shape
#
#     # 确保 C 可以整除 window_size
#     assert C % window_size == 0, "C must be divisible by window_size"
#
#     # 重新排列成 (B, num_windows, window_size, H, W)
#     x = x.view(B, C // window_size, window_size, H, W)
#
#     # 交换窗口和通道维度，使得输出形状为 (num_windows*B, window_size, H * W)
#     windows = x.view(-1, window_size, H, W)
#     windows = windows.view(B*C // window_size, window_size, H * W)
#
#     return windows, C // window_size

def channel_window_partition(x, window_size):
    B, C, H, W = x.shape

    num_full = C // window_size
    rem = C % window_size

    # 正常整除窗口
    full_part = x[:, :num_full * window_size]
    windows = full_part.reshape(B * num_full, window_size, H * W)

    # 最后扩展窗口：倒着取 window_size 个
    if rem > 0:
        num_full = num_full+1
        last_start = C - window_size
        last_win = x[:, last_start:]  # size = window_size
        last_win = last_win.view(B, window_size, H * W)
        windows = torch.cat([windows, last_win], dim=0)

    return windows, num_full, rem


# def channel_window_reverse(windows, window_size, B, C, H, W):
#     """
#     将窗口恢复成原始的输入形状
#     Args:
#         windows: (num_windows * B, window_size, H, W)
#         window_size (int): 每个窗口的大小
#         C (int): 原始输入的通道数
#         H (int): 输入图像的高度
#         W (int): 输入图像的宽度
#
#     Returns:
#         x: (B, C, H, W)，恢复后的原始图像形状
#     """
#
#     # 恢复成 [B, num_windows, window_size, H, W]
#     x = windows.view(B, C // window_size, window_size, H, W)
#
#     # 交换窗口和通道维度，使得通道维度恢复到原始形状
#     x = x.permute(0, 2, 3, 1, 4).contiguous()
#
#     # 恢复为 [B, C, H, W] 的形状
#     x = x.view(B, C, H, W)
#
#     return x


def channel_window_reverse(windows, window_size, B, C, H, W, num_full, rem):
    x = torch.zeros(B, C, H * W, device=windows.device)

    # 恢复余数部分
    if rem > 0:
        num_full = num_full - 1
        last_win = windows[B * num_full: B * (num_full + 1)].view(B, window_size, H*W)  # (B, window_size, H*W)
        # last_win = last_win.view(B, window_size, H * W)

        # 余数只来自窗口的最后 rem 个通道
        x[:, -rem:] = last_win[:, -rem:]

    # 恢复整除窗口部分
    if num_full > 0:
        full_wins = windows[:B * num_full]
        # full_wins = full_wins.view(B, num_full, window_size, H * W)
        x[:, :num_full * window_size] = full_wins.view(B, num_full * window_size, H * W)

    return x.view(B, C, H, W)


class SpectralSwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4.,
                 act_layer=nn.GELU):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size

        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = LayerNorm(dim, eps=1e-6, data_format='channels_first')
        # self.norm1 = nn.BatchNorm2d(dim)
        # self.attn = WindowAttention(input_resolution[0]*input_resolution[1], window_size=(1, self.window_size), num_heads=num_heads,qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        # self.attn = Attention_in_window(self.window_size, num_heads=num_heads)

        # self.attn = new_Attention_in_window_spectrum(self.window_size, num_heads=num_heads)
        self.attn = Attention_in_spectrum_window(self.window_size, num_heads=num_heads)
        # self.attn = Attention_in_window_27mul27(self.window_size, num_heads=num_heads)   # 这个是生成27*27的通道间的self-attention
        # self.attn = Attention_in_window_1024mul1024(self.window_size, num_heads=num_heads)  # 这个是生成像素点×像素点的self-attention
        # self.attn = fix_Attention_in_window_1024mul1024(self.window_size, num_heads=num_heads)  # 这个是用于测试self-Attention

        self.norm2 = LayerNorm(dim, eps=1e-6, data_format='channels_first')
        # self.norm2 = nn.BatchNorm2d(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)
        # self.mlp = SMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def forward(self, x):
        N, C, H, W = x.shape
        shortcut = x
        x = self.norm1(x)

        # Step 1: Shift along spectral channel (dim 1)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size,), dims=1)  # Shift channels along dim 1  shifts为负时是向0的方向移位！！！
            x_windows, num_window, rem = channel_window_partition(x, self.window_size)  # (num_windows*B, window_size, H * W)
        else:
            x_windows, num_window, rem = channel_window_partition(x, self.window_size)  # (num_windows*B, window_size, H * W)

        # Step 2: Self-attention within each window
        # mask的形状是(num_windows, window_size, window_size)
        # x_windows的形状是nW*B, window_size, H * W
        # x_windows = self.layer_norm(x_windows.transpose(1, 2)).transpose(1, 2)
        # attn_windows = self.attn(x_windows, mask=self.attn_mask)  # Apply attention
        # attn_windows = self.attn(x_windows, mask=None)
        # attn_windows = self.attn(x_windows, H, W, self.shift_size, num_window).permute(0, 2, 1)
        attn_windows = self.attn(x_windows, H, W)
        # attn_windows = self.attn(x_windows, H, W)
        # Step 3: Merge the windows back
        # attn_windows = attn_windows.view(-1, self.window_size, H * W)

        # Step 4: Reverse the cyclic shift
        if self.shift_size > 0:
            shifted_x = channel_window_reverse(attn_windows, self.window_size, N, C, H, W, num_window, rem)  # x: (B, C, H, W)，恢复后的原始图像形状
            x = torch.roll(shifted_x, shifts=(-self.shift_size,), dims=1)  # Reverse the shift
            # x = torch.roll(attn_windows, shifts=(self.shift_size,), dims=1)
        else:
            shifted_x = channel_window_reverse(attn_windows, self.window_size, N, C, H, W, num_window, rem)
            x = shifted_x
            # x = attn_windows

        # Step 5: Residual connection and feed-forward network (FFN)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


class BasicLayer(nn.Module):

    def __init__(self, dim, depth, num_heads, window_size,
                 mlp_ratio=4., downsample=None, dowmsample_dim=64,):

        super().__init__()

        # build blocks
        self.blocks = nn.ModuleList([
            SpectralSwinTransformerBlock(dim=dim,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,      # 只有在第二个block移位，且shift一半
                                 mlp_ratio=mlp_ratio)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = nn.Sequential(nn.Conv2d(dim, dowmsample_dim, kernel_size=1, stride=1, padding=0), nn.BatchNorm2d(dowmsample_dim, affine=True), nn.LeakyReLU())
            # self.downsample = nn.Conv2d(dim, dowmsample_dim, kernel_size=1)
            # self.downsample = nn.Sequential(nn.Conv2d(dim, dowmsample_dim, kernel_size=1), nn.BatchNorm2d(dowmsample_dim, affine=True), nn.LeakyReLU())
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class GraphNet(nn.Module):
    def __init__(self, c_in, hidden_size):
        super().__init__()
        self.bn_0 = gnn.LayerNorm(c_in)
        # self.gcn_1 = gnn.GCNConv(c_in, hidden_size)
        self.gcn_1 = gnn.GAT(c_in, hidden_size, num_layers=1)
        self.bn_1 = gnn.LayerNorm(hidden_size)
        # self.gcn_2 = gnn.GraphConv(hidden_size, hidden_size)
        self.gcn_2 = gnn.GAT(c_in, hidden_size, num_layers=1)
        self.bn_2 = gnn.LayerNorm(hidden_size)
        # self.gcn_3 = gnn.GraphConv(hidden_size, hidden_size)
        # self.bn_3 = gnn.BatchNorm(hidden_size)
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            # nn.Dropout(),
            nn.Linear(hidden_size // 2, hidden_size)
        )

    def forward(self, graph):
        # x_normalization = graph.x
        # h = F.relu(self.gcn_1(x_normalization, graph.edge_index))
        # h = F.relu(self.gcn_2(h, graph.edge_index))
        x_normalization = self.bn_0(graph.x)
        # if torch.any(graph.seg != 0):  # 检查是否有不等于0的元素
        #     print("有不等于0的元素")
        # else:
        #     print("所有元素都等于0")
        h = self.bn_1(F.relu(self.gcn_1(x_normalization, graph.edge_index)))
        h = self.bn_2(F.relu(self.gcn_2(h, graph.edge_index)))
        # h = self.bn_3(F.relu(self.gcn_3(h, graph.edge_index)))
        # h = F.relu(self.gcn_2(h, graph.edge_index))
        logits = self.classifier(h + x_normalization)
        # logits = self.classifier(h)
        return logits


class SubGcnFeature(nn.Module):
    def __init__(self, c_in, hidden_size):
        super().__init__()
        # self.gcn = gnn.SGConv(c_in, hidden_size, K=3)
        # self.gat = gnn.GATConv(
        #     in_channels=c_in,  # 输入特征维度，与GCN保持一致
        #     out_channels=hidden_size,  # 输出特征维度，与GCN保持一致
        #     heads=1,  # 注意力头数，1表示单头注意力
        #     concat=True  # 是否拼接多头注意力结果（单头时可设为False）
        # )
        self.gcn = gnn.GCNConv(c_in, hidden_size)
    # graph是subGraph（get_graph_list的返回值）

    def forward(self, graph):
        # .x和.edge_index是两个核心属性，分别用于存储图的节点特征和边列表
        h = F.relu(self.gcn(graph.x, graph.edge_index))
        # h = F.relu(self.gat(graph.x, graph.edge_index))
        h_avg = gnn.global_mean_pool(h, graph.batch)
        return h_avg


class Coarse_to_Fine_Net(nn.Module):

    def __init__(self, input_nc, output_nc, window_size=27, head1=4, head2=4, sp_mlp1=0.5, sp_mlp2=0.5, kernel=[15, 5], weight_key=11):
        super(Coarse_to_Fine_Net, self).__init__()
        self.input_nc = input_nc
        filters = [64, 128, 256, 512, 1024]
        # self.conv_3d = nn.Conv3d(1, 64, kernel_size=(1, 1, 270), padding=(0, 0, 0), stride=(1, 1, 1))
        # self.self_Attention = self_Attention(64, 8, 64, 0)
        # self.self_Attention1 = self_Attention2(64, 4, 64, 0)

        # self.SDABlock = SDABlock(input_nc)

        # conv_layer = nn.Conv2d(input_nc, filters[0], kernel_size=1, stride=1, padding=0)

        # self.batchsize = None
        self.SpectralSwinBasicLayer1 = BasicLayer(input_nc, depth=1, num_heads=head1, window_size=window_size,
                                                  mlp_ratio=sp_mlp1, downsample=True, dowmsample_dim=filters[1])
        self.SpectralSwinBasicLayer2 = BasicLayer(filters[1], depth=2, num_heads=head2, window_size=16,
                                                  mlp_ratio=sp_mlp2, downsample=True, dowmsample_dim=filters[0])

        # self.LSKBlock = LSKBlock(filters[0])
        self.output_nc = output_nc

        # self.conv_layer = conv_layer

        # self.conv = nn.Conv2d(input_nc, filters[0], kernel_size=1)

        # self.conv = nn.Sequential(
        #     nn.Conv2d(input_nc, filters[0], kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(filters[0], affine=True),
        #     nn.LeakyReLU())  # 必须要有这个激活

        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(filters[1], filters[0], kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(filters[0], affine=True),
        #     nn.LeakyReLU())

        # self.conv_superpixels = nn.Sequential(
        #     nn.Conv2d(filters[0], filters[0], kernel_size=1, stride=1),
        #     norm_layer(filters[0]),
            # SE_Module(ngf * 1 * 2, ratio=16),
            # nn.LeakyReLU())

        # self.global_lastconv = nn.Conv2d(filters[0], self.output_nc, kernel_size=1)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 64))
        self.layers = nn.ModuleList([])
        self.layers.append(nn.ModuleList([
            Residual(PreNorm(filters[0], self_Attention(64, 8, 64, 0))),
            Residual(PreNorm(filters[0], FeedForward(filters[0], int(filters[0]*0.5), dropout=0)))
        ]))

        self.TransformerStyleGAT = TransformerStyleGAT(nfeat=64, nhid=64, nout=64, dropout=0.4, nheads=4, alpha=0.2).to('cuda')
        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(input_nc, filters[2], kernel_size=3, stride=1, padding=1),
        #     norm_layer(filters[2], affine=True),
        #     # SE_Module(ngf * 1 * 2, ratio=16),
        #     nn.LeakyReLU())

        # 移位大小默认是window_size一半
        # self.SpectralSwinBasicLayer3 = Bgraph_outasicLayer(filters[0], (32, 32), depth=1, num_heads=2, window_size=16, mlp_ratio=1, downsample=None)
        # self.spectralformer = ViT(image_size=32, near_band=1, num_patches=270, num_classes=23, dim=64, depth=5, heads = 4,mlp_dim = 8,dropout = 0.1,emb_dropout = 0.1)
        # self.LSKBlock2 = LSKBlock2(filters[0]+2)
        self.Cluster_and_Mamba_Block = Cluster_and_Mamba_Block(filters[0])
        self.DynamicConvBlock = DynamicConvBlock(dim=filters[0], ctx_dim=filters[0], kernel_size=kernel[0], smk_size=kernel[1], num_heads=2, mlp_ratio=0.5, weight_key=weight_key, is_first=True, use_position_embedding=True)   # kernel_size为19，29都不太行
        self.lastconv = nn.Conv2d(filters[0], self.output_nc, kernel_size=1)
        # self.GraphNet = GraphNet(filters[0], filters[0])
        # self.SubGcnFeature = SubGcnFeature(filters[0], filters[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            #
            # for i in range(n_blocks):
            #     model += [ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout)]
            #     ResnetBlock的输出和输入一样，通道一样
            '''torch.Size([1, 32, 64, 64])
               torch.Size([1, 32, 64, 64])'''

    def forward(self, input, subGraph, fullGraph, classescenters):
        ############################## test1 ##############################
        # pixel_feats = self.rebuild_pixel_x(input, fullGraph.seg)
        # print(torch.equal(pixel_feats, subGraph.x))   # True!!!!!!!! 可以放心了（只有当两个张量的所有元素都相等，且形状也完全相同时，才会返回 True）
        ############################## test1 ##############################

        ############################## test2 ##############################
        # b, h, w = fullGraph.seg.shape
        # c_ori = subGraph.x.shape[-1]
        # pixel_feats = self.rebuild_pixel_x(input, fullGraph.seg)
        # subGraph.x = pixel_feats
        # padded_x, valid_mask = to_dense_batch(subGraph.x, subGraph.batch)
        # x = padded_x[valid_mask]
        # restored_output = x.view(b, h, w, c).permute(0, 3, 1, 2)
        # print(torch.equal(subGraph.x, x))     # True!!!!!!!!
        # print(torch.equal(input, restored_output))     # False!!!!!!!! 说明不能直接.view(b, h, w, c).permute(0, 3, 1, 2)，因为这2个操作相当于把【按照seg取出来的像素点强行reshape，无法对应】
        ############################## test2 ##############################

        ############################## test3 ##############################
        # restored_output2 = self.rebuild_bchw(x, fullGraph.seg, b, c, h, w)
        # print(torch.equal(input, restored_output2))    # True!!!!!!!! 可以放心了
        ############################## test3 ##############################

        ############################## how to extract input from subgraph ##############################
        # b, h, w = fullGraph.seg.shape
        # c_ori = subGraph.x.shape[-1]
        # 这里只是提供一种将内部图数据重构出欧几里得数据的思路，实际上和在dataloader中直接传入hsi是等效的,但是更慢，可以自行测试，无论是否是更高效的转换代码
        # input = self.rebuild_bchw(subGraph.x, fullGraph.seg, b, c_ori, h, w)
        # print(subGraph.x.dtype)
        # print(torch.equal(input, input2))    # True!!!!!!!!
        ############################## how to extract input from subgraph ##############################

        ############################## Coarse Stage ##############################
        spe_swin_output1 = self.SpectralSwinBasicLayer1(input)
        spe_swin_output2 = self.SpectralSwinBasicLayer2(spe_swin_output1)

        # spe_swin_output2 = self.conv1(self.conv(input))
        # spe_swin_output2 = self.conv(input)
        ############################## Coarse Stage ##############################

        (b, c, h, w) = spe_swin_output2.shape

        ############################## graph1 in Fine Stage ##############################
        # mask是(B * max_num, max_pixels_per_superpixel)
        # pixel_feats = spe_swin_output2.permute(0, 2, 3, 1).reshape(b * h * w, c)  # 这个应该是错误的，不能直接展平，而是根据每个超像素来展平像素点
        # pixel_feats = self.rebuild_pixel(spe_swin_output2, fullGraph.seg)
        pixel_feats = self.rebuild_pixel_sort_exact(spe_swin_output2, fullGraph.seg)  # 确实更快
        # print(torch.equal(pixel_feats, pixel_feats1))  True
        # padded_x的形状是torch.Size([634, 68, 64])表示634个子图，68是max_pixels_per_superpixel，valid_mask的形状是torch.Size([634, 68])
        # subGraph.batch指示每个像素点属于哪一个超像素
        padded_x, valid_mask = to_dense_batch(pixel_feats, subGraph.batch)

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=padded_x.shape[0])  # [b,1,dim]，
        superpixel_features = torch.cat((cls_tokens, padded_x), dim=1)

        for attn, ff in self.layers:
            x = attn(superpixel_features, mask=valid_mask)
            transformer_output = ff(x)
        ############################## graph1 in Fine Stage ##############################


        ############################## 若不进行Graph2 ##############################
        # transformer_output = transformer_output[:, 1:, :][valid_mask]  # shape: (真实像素数, c)
        # graph_out = self.rebuild_bchw(transformer_output, fullGraph.seg, b, c, h, w)
        ############################## 若不进行Graph2 ##############################

        ############################## graph2 in Fine Stage 若是用GIG2 ##############################
        # transformer_output = transformer_output[:, 0, :]   # torch.Size([634, 64])
        # fullGraph.x = transformer_output
        # graph_out = self.GraphNet(fullGraph)
        # ptr = fullGraph.ptr  # [B+1]
        # # 向量化的加偏移 + 还原
        # offsets = ptr[:-1].view(b, 1, 1)  # [B,1,1]
        # node_idx = fullGraph.seg + offsets  # [B,H,W]  局部编号 -> 全局编号
        # # graph_out为torch.Size([634, 64])， node_idx为torch.Size([20, 32, 32])
        # graph_out = graph_out[node_idx].permute(0, 3, 1, 2)  # [B,C,H,W]
        ############################## graph2 in Fine Stage 若是用GIG2 ##############################

        ############################## graph2 in Fine Stage 若是还用自己设计的GAT ##############################
        transformer_output = transformer_output[:, 0, :]   # torch.Size([634, 64])
        ptr = fullGraph.ptr  # [21,]，max = 634, 长度是21（20+1）
        N = transformer_output.size(0)
        # 初始化邻接矩阵
        adj = torch.zeros((N, N), dtype=torch.float)
        # 遍历每个子图
        adj[fullGraph.edge_index[0], fullGraph.edge_index[1]] = 1.0  # 没问题，edge_index是偏移的，N也是.并且最初构建的就是双向边。
        GAT_Branch_Out = self.TransformerStyleGAT(transformer_output, adj.to('cuda'))
        # ptr[-1]相当于节点总数，是结尾，不用取
        offsets = ptr[:-1].view(b, 1, 1)  # [B,1,1]
        node_idx = fullGraph.seg + offsets  # [B,H,W]  局部编号 -> 全局编号
        # graph_out为torch.Size([634, 64])， node_idx为torch.Size([20, 32, 32])
        # GAT_Branch_Out[node_idx]表示直接按照node_idx中的编号进行填入GAT_Branch_Out的各个行
        graph_out = GAT_Branch_Out[node_idx].permute(0, 3, 1, 2)  # [B,C,H,W]
        ############################## graph2 in Fine Stage 若是还用自己设计的GAT ##############################

        ############################## Cluster+Mamba and DynamicConv in Fine Stage ##############################
        global_out = self.Cluster_and_Mamba_Block(spe_swin_output2, classescenters)
        spatial_out = self.DynamicConvBlock(spe_swin_output2, global_out, global_out)  # 此处h_r=ctx，但因为self.is_first=True，所以不起作用
        ############################## Cluster+Mamba and DynamicConv in Fine Stage ##############################

        # x1 = 0.96*spatial_out+0.05*GAT_result+0.05*global_out[:, :-2, :, :]
        # x1 = 0.97 * spatial_out[1] + 0.03 * graph_out

        # x1 = 0.4 * spatial_out[1] + 0.6 * GAT_result
        # x1 = 0.7 * spatial_out[1] + 0.3 * graph_out
        x1 = spatial_out[1] + graph_out
        # x1 = 0.6 * spatial_out[1] + 0.4 * graph_out

        # x1 = 0.95 * spatial_out[1] + 0.05 * graph_out

        output = self.lastconv(x1)
        return output, spe_swin_output2

    def structural_reparam(self):
        for m in self.modules():
            if hasattr(m, 'merge_dilated_branches'):
                m.merge_dilated_branches()

    # def rebuild_pixel(self, fea, seg):
    #     """
    #     fea: [B, C, H, W] 卷积输出
    #     seg: [B, H, W]    超像素划分
    #     pixel_graph: DataBatch(x=[N, F], ...)  原始像素级图
    #     """
    #     B, C, H, W = fea.shape
    #     new_x_list = []
    #
    #     for b in range(B):
    #         img_fea = fea[b]  # [C, H, W]
    #         img_seg = seg[b]  # [H, W]
    #
    #         for sp_id in torch.unique(img_seg):  # 遍历每个超像素
    #             mask = (img_seg == sp_id)  # 该超像素的像素点
    #             # 取出这些像素的特征
    #             sp_fea = img_fea[:, mask]  # [C, num_pixels_in_sp]
    #             # 转置成 [num_pixels_in_sp, C]
    #             sp_fea = sp_fea.permute(1, 0)
    #             new_x_list.append(sp_fea)
    #
    #     new_x = torch.cat(new_x_list, dim=0)  # [N, C]，N=20480
    #     return new_x

    def rebuild_pixel_sort_exact(self, fea, seg):
        """
        fea: [B, C, H, W]
        seg: [B, H, W]  (superpixel id)
        return:
            new_x: [N, C]  (按 b → sp_id → 像素顺序)
        """
        B, C, H, W = fea.shape
        device = fea.device

        # ---- flatten ----
        fea_flat = fea.permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, C]
        seg_flat = seg.reshape(-1)  # [B*H*W]

        # ---- pixel original order ----
        pixel_idx = torch.arange(B * H * W, device=device)

        # ---- composite sort key: (b, sp_id, pixel_idx) ----
        # b = pixel_idx // (H*W)
        b_idx = pixel_idx // (H * W)

        # 关键：保证和你原来 for b → for sp_id → mask 顺序一致
        sort_key = (
                b_idx * (seg_flat.max() + 1) * (H * W)
                + seg_flat * (H * W)
                + pixel_idx
        )

        perm = torch.argsort(sort_key)
        new_x = fea_flat[perm]  # [N, C]

        return new_x

    def rebuild_bchw(self, new_x, seg, B, C, H, W):
        # 取出subgraph.x中属于某个样本中某个超像素的内部像素点，放置在对应的零张量的对应位置
        """
        new_x: [N, C]   flatten 后的像素特征
        seg: [B, H, W]  超像素划分
        B, C, H, W:     原始形状
        return:
            out: [B, C, H, W]
        """
        out = torch.zeros(B, C, H, W, device=new_x.device, dtype=new_x.dtype)
        ptr = 0  # new_x 指针

        for b in range(B):
            img_seg = seg[b]  # [H, W]
            img_out = out[b]  # [C, H, W]

            for sp_id in torch.unique(img_seg):
                mask = (img_seg == sp_id)
                num_pix = mask.sum().item()

                sp_fea = new_x[ptr:ptr + num_pix]  # [num_pix, C]
                ptr += num_pix

                # 在 PyTorch 中，tensor[i] 返回的是 原 tensor 的引用（除非显式使用 .clone()），所以通过 img_out 赋值实际上就是修改了 out。
                img_out[:, mask] = sp_fea.permute(1, 0)

        return out