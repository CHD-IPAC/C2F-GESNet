#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 10 10:34:16 2019

@author: aneesh
"""
import torch
import torch.utils.data as data
import numpy as np
from torch import optim
import torch.nn as nn
from torchvision import transforms
import math
import random
import os
import datetime
from helpers.augmentations import RandomHorizontallyFlip, RandomVerticallyFlip, \
    RandomTranspose, Compose
from helpers.my_utils import Metrics, parse_args
from torch_geometric.data import Batch
import torch.nn.functional as F
from helpers.lossfunctions import cross_entropy2d
from helpers.lossfunctions import SoftIoULoss

from networks.model_utils import init_weights, load_weights
import argparse
from einops import rearrange, reduce
from datetime import datetime
from torch_geometric.data import Data, Batch

import glob
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# device = 'cuda'


def setup_seed(seed):
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # np.random.seed(seed)
    # random.seed(seed)
    # torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# 设置随机数种子
setup_seed(50)


def CenterClipper(CJC_criterion):
    CJC_criterion.weightcenters.data.clamp_(0, 1)


def kl_divergence_loss(out1, out2):

    out1_log = F.log_softmax(out1, dim=-1)
    out2_soft = F.softmax(out2, dim=-1)
    return F.kl_div(out1_log, out2_soft, reduction='batchmean')


class FocalLoss(nn.Module):
    def __init__(self, class_num, alpha=None, gamma=3, use_alpha=False, size_average=True):
        super(FocalLoss, self).__init__()
        self.class_num = class_num
        self.gamma = gamma
        if use_alpha:
            self.alpha = torch.tensor(alpha).view(-1).cuda()  # 形状应为 (class_num,)
        else:
            self.alpha = None
        self.use_alpha = use_alpha
        self.size_average = size_average

    def forward(self, pred, target):
        # pred: (b, c, h, w), target: (b, h, w)
        b, c, h, w = pred.shape

        # Apply softmax to get probabilities along the class dimension
        prob = F.softmax(pred, dim=1)  # (b, c, h, w)
        prob = prob.clamp(min=1e-4, max=1.0)  # Avoid log(0)

        # Convert target to one-hot encoding (b, c, h, w)
        target_ = torch.zeros_like(prob).scatter_(1, target.unsqueeze(1), 1.0)  # (b, c, h, w)

        if self.use_alpha and self.alpha is not None:
            # Gather alpha values based on target labels
            alpha = self.alpha[target]  # Shape: (b, h, w)
            alpha = alpha.view(b, 1, h, w)  # 扩展为 (b, 1, h, w)
            batch_loss = - alpha * torch.pow(1 - prob, self.gamma)
            batch_loss = batch_loss * prob.log() * target_
        else:
            batch_loss = - torch.pow(1 - prob, self.gamma) * prob.log() * target_

        # Sum over class dimension
        batch_loss = batch_loss.sum(dim=1)  # (b, h, w)

        # Calculate mean or sum over batch and spatial dimensions
        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()

        return loss


def train(epoch=0):
    global trainloss
    trainloss2 = AverageMeter()

    print('\nTrain Epoch: %d' % epoch)

    net.train()

    running_loss = 0.0

    # for idx, (hsi_ip, labels) in enumerate(trainloader, 0):
    criterion_name = str(criterion)
    print('这次使用的loss函数是:', criterion_name)
    for idx, batch in enumerate(trainloader, 0):  # enumerate 函数来迭代 trainloader 中的每个批次数据

        # print(idx)                               # 其中idx的（最大值+1）表示这个trainloader有多少个batch
        # 其中batch实际上是__getitem__中返回的{'hsi': hsi,
        #                                   'label': label,
        #                                   'idx': idx}，但是上式中的idx与括号内的idx无关
        # if not args.network_arch == 'small_batches_mamba':
        hsi_ip = batch['hsi'].to(device)
        # print(len(hsi_ip))    # 结果都是32，说明舍弃了最后一个不为整数的batch
        labels = batch['label']
        # print(labels)  一个个的标号，非像素值
        # superpixels_Q = batch['superpixels_Q']
        # superpixels_A = batch['superpixels_A']
        subGraph = batch['subGraph'].to(device)  # DataBatch(x=[20480, 270], edge_index=[2, 66660], batch=[20480], ptr=[580])
        fullGraph = batch['fullGraph'].to(device)  # DataBatch(edge_index=[2, 2680], seg=[20, 32, 32], batch=[579], ptr=[21])
        N = fullGraph.seg.size(0)

        if args.network_arch == 'small_batches' or args.network_arch == 'CLMGNet' or args.network_arch == 'MsGsFNet' or args.network_arch == 'small_batches_mamba' or args.network_arch == 'CEGCN' or args.network_arch == 'WFCG':
            if args.patch_based:
                labels1 = labels
            if args.network_arch == 'small_batches' or args.network_arch == 'small_batches_mamba':
                # outputs, x1 = net(hsi_ip.to(device), superpixels_Q, superpixels_A, subGraph, fullGraph, CJC_criterion.classescenters)
                outputs, x1 = net(hsi_ip, subGraph, fullGraph, CJC_criterion.classescenters)
                loss = criterion(outputs, labels.to(device))  # 求的是一个batch的平均loss,本身labels的shape是[32, 32, 32]，只有一个通道。但outputs是[32, 23, 32, 32]，
                loss2 = CJC_criterion(x1, labels)
                loss += args.mu * loss2
                optimizer.zero_grad()  # optimizer, optimizer_CJC分别是两个loss的更新器
                optimizer_CJC.zero_grad()
                loss.backward()
                for param in CJC_criterion.parameters():
                    param.grad.data *= (1. / args.mu)     # ????????????????    类间应该乘1/0.1  类内应该乘1/90
                    optimizer_CJC.step()
                optimizer.step()
            elif args.network_arch == 'MsGsFNet' or args.network_arch == 'CLMGNet':
                outputs, att = net(hsi_ip.to(device))
                if args.patch_based:
                    labels1 = labels
                else:
                    labels1 = rearrange(labels, 'b s c -> b (s c)', b=labels.shape[0])
                loss = criterion(outputs, labels.to(device))  # 求的是一个batch的平均loss,本身labels的shape是[32, 32, 32]，只有一个通道。但outputs是[32, 23, 32, 32]，
                loss2 = CJC_criterion(att, labels1, outputs, loss)
                # 那么这个求loss就是想让逐像素的每个通道的标签值求个最大值（这个求最大值非常重要！！！）选出最有可能的呢个标签去和真实标签来求loss。注意：看这几个通道的分数谁最高（这个取最大值在训练中是交叉熵函数实现的，而在推理时是手动实现的）
                loss += args.mu * loss2
                optimizer.zero_grad()  # optimizer, optimizer_CJC分别是两个loss的更新器
                optimizer_CJC.zero_grad()
                loss.backward()
                for param in CJC_criterion.parameters():
                    param.grad.data *= (1. / args.mu)
                    optimizer_CJC.step()
                CenterClipper(CJC_criterion)
                optimizer.step()
            elif args.network_arch == 'CEGCN' or args.network_arch == 'WFCG':
                outputs = net(hsi_ip.to(device), superpixels_Q.to(device), superpixels_A.to(device))
                loss = criterion(outputs, labels.to(device))
                # loss_iou = SoftIoULoss(outputs, labels.to(device))
                # loss = loss + loss_iou
                optimizer.zero_grad()
                loss.backward()
                # print('{} optim: {}'.format(epoch, optimizer.param_groups[0]['lr']))
                optimizer.step()
        else:
            if args.network_arch == 'DBMGNet':
                outputs, out1, out2 = net(rearrange(hsi_ip, 'b c h w -> b c (h w)').to(device))
                loss = criterion(outputs, labels.to(device)) + criterion(out1, labels.to(device)) + criterion(out2, labels.to(device)) + kl_divergence_loss(
                    out1, out2) + kl_divergence_loss(out2, out1)
            elif args.network_arch == 'MambaLG':
                outputs, x_s = net(hsi_ip.to(device))
                loss = criterion(outputs, labels.to(device))
                # celoss = criterion(outputs, labels.to(device))
                # w = (labels != 0).to(device)
                # threshold = 1.5  # 定义较大值的阈值:1.5
                # required_count = 5  # 需要的较大值数量:5
                # large_value_count = torch.sum(x_s > threshold)  # 计算大于阈值的元素数量
                # count_constraint = torch.relu(required_count - large_value_count)  # 计算缺少的数量
                # l1loss = torch.norm(x_s, p=1) / x_s.shape[3]
                # pt = torch.exp(-celoss)
                # focal_loss = (1 - pt) ** 2 * celoss
                # loss = focal_loss.mul(w).sum() / w.sum() + 2 * l1loss + count_constraint.to(device)
            else:
                outputs, _ = net(hsi_ip.to(device))
                loss = criterion(outputs, labels.to(device))
            # loss_iou = SoftIoULoss(outputs, labels.to(device))
            # loss = loss + loss_iou
            optimizer.zero_grad()
            loss.backward()
            # print('{} optim: {}'.format(epoch, optimizer.param_groups[0]['lr']))
            optimizer.step()

        running_loss += loss.item()
        trainloss2.update(loss.item(), N)

        # 这里需要修改，longkou和german是5，honghu和hanchuan是2，对于个数不足以构成一个batch的，只是不显示loss罢了
        if (idx + 1) % 5 == 0:
            print('[Epoch %d, Batch %5d] 每一个batch的平均loss是: %.3f' % (epoch + 1, idx + 1, running_loss / 5))
            running_loss = 0.0

    trainloss.append(trainloss2.avg)  # 把每一个batch的平均loss加入列表


def val(epoch=0):
    global valloss
    valloss2 = AverageMeter()
    truth = []
    pred = []

    print('\nVal Epoch: %d' % epoch)

    net.eval()

    valloss_fx = 0.0

    with torch.no_grad():
        # for idx, ( hsi_ip, labels) in enumerate(valloader, 0):
        for idx, batch in enumerate(valloader, 0):  # 一个个batch
            #        print(idx)
            # if not args.network_arch == 'small_batches_mamba':
            hsi_ip = batch['hsi'].to(device=device)
            labels = batch['label'].to(device=device)
            # superpixels_Q = batch['superpixels_Q'].to(device=device)
            # superpixels_A = batch['superpixels_A'].to(device=device)
            subGraph = batch['subGraph'].to(device)  # DataBatch(x=[20480, 270], edge_index=[2, 66660], batch=[20480], ptr=[580])
            fullGraph = batch['fullGraph'].to(device=device)
            N = fullGraph.seg.size(0)
            if args.network_arch == 'small_batches' or args.network_arch == 'small_batches_mamba':
                # outputs, x1 = net(hsi_ip.to(device), superpixels_Q, superpixels_A, subGraph, fullGraph, CJC_criterion.classescenters)
                outputs, x1 = net(hsi_ip, subGraph, fullGraph, CJC_criterion.classescenters)
                if args.patch_based:
                    labels1 = labels
                loss = criterion(outputs, labels.to(device))  # 求的是一个batch的平均loss
                loss2 = CJC_criterion(x1, labels)
                loss += args.mu * loss2
            elif args.network_arch == 'MsGsFNet' or args.network_arch == 'CLMGNet':
                outputs, att = net(hsi_ip.to(device))
                if args.patch_based:
                    labels1 = labels
                else:
                    labels1 = rearrange(labels, 'b s c -> b (s c)', b=labels.shape[0])
                loss = criterion(outputs, labels.to(device))  # 求的是一个batch的平均loss
                loss2 = CJC_criterion(att, labels1, outputs, loss)
                loss += args.mu * loss2
            elif args.network_arch == 'CEGCN' or args.network_arch == 'WFCG':
                outputs = net(hsi_ip.to(device), superpixels_Q.to(device), superpixels_A.to(device))
                loss = criterion(outputs, labels.to(device))
            elif args.network_arch == 'DBMGNet':
                outputs, out1, out2 = net(rearrange(hsi_ip, 'b c h w -> b c (h w)').to(device))
                loss = criterion(outputs, labels.to(device)) + criterion(out1, labels.to(device)) + criterion(out2, labels.to(device)) + kl_divergence_loss(out1, out2) + kl_divergence_loss(out2, out1)
            else:
                outputs, att = net(hsi_ip.to(device))
                loss = criterion(outputs, labels.to(device))
            # labels1 = rearrange(labels, 'b s c -> b (s c)', b=labels.shape[0])
            # loss2 = CJC_criterion(att, labels1, outputs, loss)
            # loss += args.mu * loss2
            # print('min:',torch.min(outputs),'--',torch.max(outputs))
            # labels = labels.unsqueeze(1)
            # labels = labels.repeat(1, 10, 1, 1)
            # loss = criterion(outputs, labels.to(device))
            # loss_iou = SoftIoULoss(outputs, labels.to(device))
            # loss = loss +loss_iou

            valloss_fx += loss.item()

            valloss2.update(loss.item(), N)
            # append就是把一个个小图的标签都展平（第一行后紧跟第二行），放入列表
            truth = np.append(truth, labels.cpu().numpy())                   # print(outputs.shape)   torch.Size([32, 23, 32, 32])---honghu
            pred = np.append(pred, outputs.max(1)[1].cpu().numpy())          # outputs.max(1)[1] 用于从模型的输出中提取32个样本所有通道预测的类别概率最大值的索引，(1)表示第一个维度，所以pred的shape也应是一个个[32,32,32]

    print('VAL: %d loss: %.3f' % (epoch + 1, valloss_fx / (idx + 1)))
    valloss.append(valloss2.avg)
    # 把32个样本的真值labels和他们的预测值做一个计算
    return perf(truth, pred), (valloss_fx / (idx + 1)), perf.c.shape[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='AeroRIT baseline evalutions')

    ### 0. Config file?
    parser.add_argument('--config-file', default=None, help='Path to configuration file')

    ### 1. Data Loading
    # parser.add_argument('--hsi_c', default='HanChuan', help='Load HSI Radiance or Reflectance data?')
    # parser.add_argument('--hsi_c', default='HongHu', help='Load HSI Radiance or Reflectance data?')
    # parser.add_argument('--hsi_c', default='LongKou', help='Load HSI Radiance or Reflectance data?')
    parser.add_argument('--hsi_c', default='Qingyun', help='Load HSI Radiance or Reflectance data?')

    # parser.add_argument('--hsi_c', default='Tangdaowan', help='Load HSI Radiance or Reflectance data?')
    # parser.add_argument('--hsi_c', default='Pingan', help='Load HSI Radiance or Reflectance data?')
    # parser.add_argument('--hsi_c', default='rad', help='Load HSI Radiance or Reflectance data?')

    # parser.add_argument('--rate_of_trainset', default='40')
    # parser.add_argument('--rate_of_trainset', default='35')
    # parser.add_argument('--rate_of_trainset', default='30')
    parser.add_argument('--rate_of_trainset', default='25')
    # parser.add_argument('--rate_of_trainset', default='20')
    # parser.add_argument('--rate_of_trainset', default='15')
    # parser.add_argument('--rate_of_trainset', default='10')
    # parser.add_argument('--rate_of_trainset', default='5')

    # parser.add_argument('--patchsize', default='32')

    # parser.add_argument('--SLIC_SCALE', default='3')
    # parser.add_argument('--SLIC_SCALE', default='4')
    # parser.add_argument('--SLIC_SCALE', default='5')
    # parser.add_argument('--SLIC_SCALE', default='6')
    # parser.add_argument('--SLIC_SCALE', default='8')
    # parser.add_argument('--SLIC_SCALE', default='10')
    # parser.add_argument('--SLIC_SCALE', default='12')
    # parser.add_argument('--SLIC_SCALE', default='20')
    parser.add_argument('--SLIC_SCALE', default='25')  # 25及以上是最新的分割
    # parser.add_argument('--SLIC_SCALE', default='30')
    # parser.add_argument('--SLIC_SCALE', default='40')
    # parser.add_argument('--SLIC_SCALE', default='50')

    # parser.add_argument('--SLIC_SCALE', default='Graph_3')
    # parser.add_argument('--SLIC_SCALE', default='Graph_4')
    # parser.add_argument('--SLIC_SCALE', default='Graph_5')
    # parser.add_argument('--SLIC_SCALE', default='Graph_6')
    # parser.add_argument('--SLIC_SCALE', default='Graph_8')
    # parser.add_argument('--SLIC_SCALE', default='Graph_12')
    # parser.add_argument('--SLIC_SCALE', default='Graph_10')
    # parser.add_argument('--SLIC_SCALE', default='Graph_20')

    parser.add_argument('--use_augs', action='store_false', default=False, help='Use data augmentations?')

    if parse_args(parser).hsi_c =='HanChuan':
        parser.add_argument('--bands', default=274, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=17, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=16, type=int)
        parser.add_argument('--head1', default=2, type=int)  # must be （int）**2
        parser.add_argument('--head2', default=2, type=int)  # must be （int）**2
        parser.add_argument('--sp_mlp1', default=1)
        parser.add_argument('--sp_mlp2', default=0.5)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=9)
    elif parse_args(parser).hsi_c =='HongHu':
        parser.add_argument('--bands', default=270, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=23, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=16, type=int)
        parser.add_argument('--head1', default=2, type=int)  # must be （int）**2   2
        parser.add_argument('--head2', default=2, type=int)  # must be （int）**2   2
        parser.add_argument('--sp_mlp1', default=1)
        parser.add_argument('--sp_mlp2', default=0.5)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=9)
    elif parse_args(parser).hsi_c =='LongKou':
        parser.add_argument('--bands', default=270, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=10, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=16, type=int)
        parser.add_argument('--head1', default=2, type=int)  # must be （int）**2
        parser.add_argument('--head2', default=2, type=int)  # must be （int）**2
        parser.add_argument('--sp_mlp1', default=1)
        parser.add_argument('--sp_mlp2', default=0.5)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=9)
    elif parse_args(parser).hsi_c =='rad':
        parser.add_argument('--bands', default=51, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=6, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=256, type=int)
    elif parse_args(parser).hsi_c =='Tangdaowan':
        parser.add_argument('--bands', default=176, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=19, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=44, type=int)
        parser.add_argument('--head1', default=16, type=int)  # must be （int）**2
        parser.add_argument('--head2', default=16, type=int)  # must be （int）**2
        parser.add_argument('--sp_mlp1', default=8)
        parser.add_argument('--sp_mlp2', default=4)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=11)
    elif parse_args(parser).hsi_c =='Qingyun':
        parser.add_argument('--bands', default=176, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=7, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=16, type=int)
        parser.add_argument('--head1', default=2, type=int)  # must be （int）**2
        parser.add_argument('--head2', default=2, type=int)  # must be （int）**2
        parser.add_argument('--sp_mlp1', default=1)
        parser.add_argument('--sp_mlp2', default=0.5)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=9)
    elif parse_args(parser).hsi_c =='Pingan':
        parser.add_argument('--bands', default=176, help='Which bands category to load \
                                - 3: RGB, 4: RGB + 1 Infrared, 6: RGB + 3 Infrared, 31: Visible, 51: All', type=int)
        parser.add_argument('--num_class', default=11, help='The number of categories of the data', type=int)
        parser.add_argument('--inner_nc', default=64, type=int)
        parser.add_argument('--window_size', default=22, type=int)
        parser.add_argument('--head1', default=16, type=int)  # must be （int）**2
        parser.add_argument('--head2', default=16, type=int)  # must be （int）**2
        parser.add_argument('--sp_mlp1', default=0.5)
        parser.add_argument('--sp_mlp2', default=0.5)
        parser.add_argument('--kernel', default=[15, 5])
        parser.add_argument('--weight_key', default=11)

    ### 2. Network selectionsv       vcnbfgvbnnuizasimasagshn
    ### a. Which network?

    parser.add_argument('--network_arch', default='small_batches_mamba', help='Network a  rchitecture?')

    # parser.add_argument('--network_arch', default='unetm', help='Network a  rchitecture?')

    # parser.add_argument('--network_arch', default='segnetm', help='Network a  rchitecture?')
    # parser.add_argument('--network_arch', default='SS3FCN', help='Network a  rchitecture?')
    # parser.add_argument('--network_arch', default='FullyContNet', help='Network a  rchitecture?')
    # parser.add_argument('--network_arch', default='MsGsFNet', help='Network a  rchitecture?')

    # parser.add_argument('--network_arch', default='GSCVIT', help='Network a  rchitecture?')
    # parser.add_argument('--network_arch', default='DBCTNet', help='Network a  rchitecture?')   # 52.5

    # parser.add_argument('--network_arch', default='MambaHSI', help='Network a  rchitecture?')
    # parser.add_argument('--network_arch', default='MambaLG', help='Network a  rchitecture?')

    # parser.add_argument('--network_arch', default='DBMGNet', help='Network a  rchitecture?')

    parser.add_argument('--use_mini', action='store_true', help='Use mini version of network?')

    ### b. ResNet config
    parser.add_argument('--resnet_blocks', default=6, help='How many blocks if ResNet architecture?', type=int)

    ### c. UNet configs
    parser.add_argument('--use_SE', default=True, action='store_true', help='Network uses SE Layer?')
    parser.add_argument('--use_preluSE', default=True, action='store_true',
                        help='SE layer uses ReLU or PReLU activation?')

    ### Save weights post network config
    parser.add_argument('--network_bestoa_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestoa_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, parse_args(parser).network_arch,
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--network_bestMiou_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestMiou_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, parse_args(parser).network_arch,
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--network_bestaa_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestaa_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, parse_args(parser).network_arch,
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--network_bestmds_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestmds_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, parse_args(parser).network_arch,
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
###########################################################################################
    parser.add_argument('--CJC_criterion_bestoa_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestoa_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, 'CJC_criterion',
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--CJC_criterion_bestMiou_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestMiou_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, 'CJC_criterion',
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--CJC_criterion_bestaa_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestaa_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, 'CJC_criterion',
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    parser.add_argument('--CJC_criterion_bestmds_weights_path',
                        default='//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestmds_//{}//{} in rate of {}.pt'.format(
                            parse_args(parser).hsi_c, 'CJC_criterion',
                            parse_args(parser).rate_of_trainset),
                        help='Path to Saved Network weights')
    # parser.add_argument('--network_bestoa_weights_path',
    #                     default='E:\Something\pretrainedweightssavedmodels\\_bestoa_\\rad\\ final not stack sda but use no loss UniRepLKNetBlock_stages_avgmax',
    #                     help='Path to Saved Network weights')
    # parser.add_argument('--network_weights_path',
    #                     default='E:\Something\pretrainedweightssavedmodels\\rad\\ final not stack sda but use no loss UniRepLKNetBlock_stages_avgmax',
    #                     help='Path to Saved Network weights')

    # parser.add_argument('--network_weights_path',default='E:\Something\pretrainedweightssavedmodels\honghu\ final use reparams and lsk.pt',help='Path to Saved Network weights')

    parser.add_argument('--The_txt_of_dataloder_train_shuffle',
                        default='E:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Image32_step_patch\seed10_25_train_shuffle.txt',
                        help='')
    parser.add_argument('--The_txt_of_dataloder_val_shuffle',
                        default='E:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Image32_step_patch\seed10_25_test.txt',
                        help='')

    ### Use GPU or not
    parser.add_argument('--use_cuda', action='store_true', default=True, help='use GPUs?')

    ### Hyperparameters
    parser.add_argument('--batch_size', default=20, type=int, help='Number of images sampled per minibatch?')
    parser.add_argument('--init_weights', default='kaiming', help="Choose from: 'normal', 'xavier', 'kaiming'")
    parser.add_argument('--learning_rate', default=1e-3, type=int,
                        help='Initial learning rate for training the network?')  # 1e-4
    parser.add_argument('--epochs', default=600, type=int, help='Maximum number of epochs?')

    ### Pretrained representation present?
    parser.add_argument('--pretrained_weights', default=None, help='Path to pretrained weights for network')
    parser.add_argument('--weight_decay', '--wd', default=1e-4, type=float, help='weight decay for swl (default: 1e-4)')
    if parse_args(parser).network_arch == 'CLMGNet':
        parser.add_argument('--mu', type=float, default=10, help='weight of category consistency loss')
    else:
        if parse_args(parser).hsi_c == 'rad':
            parser.add_argument('--mu', type=float, default=0.13,
                                help='weight of category consistency loss')
        else:
            parser.add_argument('--mu', type=float, default=90, help='weight of category consistency loss')
    parser.add_argument('--lr', default=0.001, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')

    parser.add_argument('--patch_based', default=False, type=bool)
    args = parse_args(parser)
    print(args)

    if args.use_cuda or torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'

    if args.hsi_c == 'rad':
        perf = Metrics(ignore_index=5)
    else:
        perf = Metrics(ignore_index=0)
    if args.use_augs:
        augs = []
        augs.append(RandomHorizontallyFlip(p=0.5))  # 随机水平翻转
        augs.append(RandomVerticallyFlip(p=0.5))  # 随机垂直翻转
        augs.append(RandomTranspose(p=0.5))  # 转置
        augs_tx = Compose(augs)
    else:
        augs_tx = None
# 以下的tx并没有用到，实际上是在数据加载器中自行定义的
    tx = transforms.Compose([
        transforms.ToPILImage(),  # 将张量转为PIL图片，由小数转为0-255之间的像素值
        transforms.ToTensor(),
        # transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]), #数据标准化
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # 数据标准化
    ])

    hsi_mode = 'all'
    # else:
    #     raise NotImplementedError('required parameter not found in dictionary')

    def custom_collate_fn(batch):
        # 1. subGraph 批处理
        subGraph_list = [data for item in batch for data in item['subGraph']]
        subGraph_batch = Batch.from_data_list(subGraph_list)
        # 其中batch属性指示什么，主要是要看什么是节点，那么就是看list中每一个x指示的是什么，batch指示的就是每个节点属于哪个比它更大一号的图。
        # 每一个list中data对象就是这个更大一号的图（目前节点的容器）
        # 像素点<超像素<单个样本

        # 2. fullGraph 批处理
        data_list = []
        for fg, seg in zip([item['fullGraph'] for item in batch],
                           [item['Seg'] for item in batch]):
            edge_index = torch.tensor(fg, dtype=torch.long)
            seg = torch.tensor(seg, dtype=torch.long)  # [H, W]
            num_nodes = seg.max() + 1  # ！！！！！
            seg = seg.unsqueeze(0)  # 保留成 [1, H, W]  确实是从0开始
            # 如果节点总数没指定或者计算不正确，edge_index 的偏移就会出错
            data_list.append(Data(edge_index=edge_index, seg=seg, num_nodes=num_nodes))  # 这个要非常小心孤立节点的存在（会导致节点数量默认不对）
        fullGraph_batch = Batch.from_data_list(data_list)

        # 3. 其他字段
        exclude_keys = {'subGraph', 'fullGraph', 'Seg_GiG'}
        other_data_combined = {}
        for key in batch[0]:
            if key in exclude_keys:
                continue
            if isinstance(batch[0][key], torch.Tensor):
                other_data_combined[key] = torch.stack([item[key] for item in batch])
            else:
                other_data_combined[key] = [item[key] for item in batch]

        return {
            'subGraph': subGraph_batch,
            'fullGraph': fullGraph_batch,
            **other_data_combined
        }

    if args.network_arch == 'small_batches_mamba':
        from helpers.my_utils import AeroCLoader, AverageMeter, LongKouLoader, HongHuLoader, \
            HanChuanLoader, TangdaowanLoader, QingyunLoader, PinganLoader
    else:
        from helpers.utils import AeroCLoader, AverageMeter, LongKouLoader, HongHuLoader, \
            HanChuanLoader, TangdaowanLoader, QingyunLoader, PinganLoader

    if args.hsi_c == 'rad' or args.hsi_c == 'ref':
        trainset = AeroCLoader(set_loc='left', set_type='train', size='small',
                               hsi_sign=args.hsi_c, hsi_mode=hsi_mode, transforms=tx, augs=augs_tx)
        valset = AeroCLoader(set_loc='mid', set_type='test', size='small',
                             hsi_sign=args.hsi_c, hsi_mode=hsi_mode, transforms=tx)
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False)
        # Pre-computed weights using median frequency balancing
        weights = [1.11, 0.37, 0.56, 4.22, 6.77, 1.0]  # 加上背景是6类,ignore_index=5,可以调整损失函数中不同类别的重要性，使得模型更加关注样本数量较少的类别
        # weights = [6.43, 2.13, 3.23,  24.15, 38.79,1.0]
        weights = torch.FloatTensor(weights)
        criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=5)
    elif args.hsi_c == 'LongKou':
        trainset = LongKouLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx,
                                 augs=augs_tx)  # first_train second_train third_train fourth_train fifth_train
        valset = LongKouLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='NEW_seed10_{}_test'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx)
        ## first_val second_val third_val fourth_val fifth_val
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
        # Pre-computed weights using median frequency balancing
        # weights = [1.0, 7.46, 21.82, 135.41, 3.11, 30.4, 8.23, 3.73, 20.59, 48.36]
        # weights = [1.0, 8.85, 27.46, 40.02, 3.36, 49.27, 9.04, 3.14, 21.38, 31.46]
        # weights = [1.0, 8.39, 21.51, 55.34, 3.38, 32.57, 12.51, 3.02, 20.29, 34.98]
        # weights = [1.0, 8.81, 25.76, 59.52, 3.2, 40.09, 11.82, 2.99, 21.66, 36.33]
        weights = [1.0, 8.44, 31.93, 74.69, 3.25, 37.89, 11.07, 3.07, 19.35, 28.07]
        weights = torch.FloatTensor(weights)
        # criterion = FocalLoss()
        # criterion = CategoryConsistencyLoss
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights, use_alpha=True)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)
        # criterion = cross_entropy2d(reduction='mean', ignore_index=0)

    elif args.hsi_c == 'HongHu':
        if args.network_arch == 'CEGCN':
            SLIC_SCALE = 'CEGCN'
        else:
            SLIC_SCALE = args.SLIC_SCALE
        trainset = HongHuLoader(SLIC_SCALE=SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx,
                                augs=augs_tx)  # first_train second_train third_train fourth_train fifth_train
        valset = HongHuLoader(SLIC_SCALE=SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='NEW_seed10_{}_test'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx)
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)  # 打乱数据在custom_collate_fn之前已经完成
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)

        output_file = args.The_txt_of_dataloder_train_shuffle
        with open(output_file, 'w') as f:
            pass    # 清空
            for batch_indices in trainloader.batch_sampler:
                # 获取这个 batch 中对应的文件名
                batch_filenames = [trainset.filelist[i] for i in batch_indices]
                # 将每个文件名写入文件，一行一个
                for filename in batch_filenames:
                    f.write(filename + '\n')

        # Pre-computed weights using median frequency balancing tiao zheng zhi meiyou 0 de weight
        weights = [1.0, 35.01, 100.92, 16.13, 3.13, 64, 7.28, 11.39, 102.67, 25.68, 26.87, 32.15, 32.21, 13.62, 56.37,
                   235.48, 53.74, 116.68, 59.11, 43.87, 65.95, 300.89, 98.4, ]
        weights = torch.FloatTensor(weights)
        # criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)

    elif args.hsi_c == 'HanChuan':
        trainset = HanChuanLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx,
                                  augs=augs_tx)  ## first_train second_train third_train fourth_train fifth_train
        valset = HanChuanLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='NEW_seed10_{}_test'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx)
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
        weights = [1.0, 5.67, 7.66, 24.01, 36.91, 135.91, 30.98, 34.01, 10.92, 20.27, 19.37, 12.18, 28.55, 23.88, 8.68,
                   88.01, 3.63]
        weights = torch.FloatTensor(weights)
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights, use_alpha=True)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)

    elif args.hsi_c == 'Pingan':
        trainset = PinganLoader(rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all',
                                 transforms=tx,
                                 augs=augs_tx)  # first_train second_train third_train fourth_train fifth_train
        valset = PinganLoader(rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all',
                               transforms=tx)
        ## first_val second_val third_val fourth_val fifth_val
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False)
        weights = [1.0, 7.42, 0.65, 32.51, 3.96, 15.32, 24.78, 16.91, 4.5, 36.42, 1.37]
        weights = torch.FloatTensor(weights)
        # criterion = FocalLoss()
        # criterion = CategoryConsistencyLoss
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights, use_alpha=True)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)

    elif args.hsi_c == 'Qingyun':
        trainset = QingyunLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx,
                                 augs=augs_tx)  # first_train second_train third_train fourth_train fifth_train
        valset = QingyunLoader(SLIC_SCALE=args.SLIC_SCALE, rate_of_trainset=args.rate_of_trainset, set_type='NEW_seed10_{}_test'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx)
        ## first_val second_val third_val fourth_val fifth_val
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
        # Pre-computed weights using median frequency balancing
        weights = [1.0, 7.45, 10.65, 149.65, 152.88, 9.42, 8.14]
        # weights = [0, 0.809, 1.158, 16.268, 16.631, 1.025, 0.950]
        weights = torch.FloatTensor(weights)
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights, use_alpha=True)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)

    elif args.hsi_c == 'Tangdaowan':
        trainset = TangdaowanLoader(rate_of_trainset=args.rate_of_trainset, set_type='{}percent_train_aug1'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx,
                                 augs=augs_tx)  # first_train second_train third_train fourth_train fifth_train
        valset = TangdaowanLoader(rate_of_trainset=args.rate_of_trainset, set_type='NEW_seed10_{}_test'.format(args.rate_of_trainset), hsi_mode='all', transforms=tx)
        ## first_val second_val third_val fourth_val fifth_val
        trainloader = data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
        valloader = data.DataLoader(valset, batch_size=args.batch_size, shuffle=False)
        weights = [1.0, 8.77, 4.71, 8.5, 3.72, 75.69, 7.86, 16.23, 4.13, 8.35, 143.5, 11.62, 212.71, 77.19, 237.97, 18.05, 1.802, 24.18, 7.3]
        weights = torch.FloatTensor(weights)
        if args.network_arch == 'DBCTNet':
            criterion = FocalLoss(class_num=args.num_class, gamma=float(0.4), alpha=weights, use_alpha=True)
        else:
            criterion = cross_entropy2d(reduction='mean', weight=weights.cuda(), ignore_index=0)

    num_class = args.num_class
    if args.network_arch == 'resnet':
        from networks.resnet6 import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class, n_blocks=args.resnet_blocks)
    elif args.network_arch == 'Resnet6Ghostv2':
        from networks.resnet6_ghostv2 import Resnet6Ghostv2

        # from networks.resnet6_ghostv2_2 import Resnet6Ghostv2
        net = Resnet6Ghostv2(args.bands, num_class, n_blocks=args.resnet_blocks)
    elif args.network_arch == 'Resnet6efficientvit':
        from networks.resnet6_3efficientvit import ResnetGenerator

        # from networks.resnet6_4shortcut import ResnetGenerator
        net = ResnetGenerator(args.bands, num_class, n_blocks=args.resnet_blocks)

    elif args.network_arch == 'SS3FCN':
        from networks.SS3FCN import SS3FCN
        if args.hsi_c == 'Qingyun':
            net = SS3FCN(num_class, QUH=True)
        else:
            net = SS3FCN(num_class)

    elif args.network_arch == 'CEGCN':
        from networks.CEGCN import CEGCN

        net = CEGCN(32, 32, args.bands, num_class, model='normal')  # smoothed

    elif args.network_arch == 'WFCG':
        from networks.WFCG import WFCG

        net = WFCG(32, 32, args.bands, num_class, model='normal')

    elif args.network_arch == 'GSCVIT':
        if args.patch_based:
            from networks.original_gscvit import gscvit
        else:
            from networks.gscvit import gscvit

        net = gscvit(dataset=args.hsi_c)
        from timm.models.vision_transformer import _cfg
        net.default_cfg = _cfg()

    elif args.network_arch == 'DBCTNet':
        if args.patch_based:
            from networks.orginal_DBCTNet import DBCTNet
        else:
            from networks.DBCTNet import DBCTNet
        if args.hsi_c == 'rad':
            patch = 64
        else:
            patch = 32
        net = DBCTNet(bands=args.bands, num_class=num_class, patch=patch)

    elif args.network_arch == 'FullyContNet':
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        parser1 = argparse.ArgumentParser(description="test")
        args1 = parser1.parse_args()
        args1.network = 'FContNet'
        args1.head = 'psp'
        args1.mode = 'p_s_c'
        args1.network = 'FContNet'
        from networks.FullyContNet import fucontnet

        net = fucontnet(args1, args.bands, num_class).cuda()

    elif args.network_arch == 'lskandreparamed':
        from networks.lskandreparamed import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class)

    elif args.network_arch == 'MsGsFNet':
        from networks.MsGsFNet import MsGsFNet

        net = MsGsFNet(args.bands, num_class, args.patch_based, inner_nc=64)

    elif args.network_arch == 'small_batches':

        from networks.small_batches import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class, window_size=args.window_size, head1=args.head1, head2=args.head2)

    elif args.network_arch == 'small_batches_mamba':

        from networks.small_batches_mamba import Coarse_to_Fine_Net

        net = Coarse_to_Fine_Net(args.bands, num_class, window_size=args.window_size, head1=args.head1, head2=args.head2, sp_mlp1=args.sp_mlp1, sp_mlp2=args.sp_mlp2, kernel=args.kernel, weight_key=args.weight_key)

    elif args.network_arch == 'DBMGNet':

        from networks.DBMGNet import DBMGNet

        net = DBMGNet(args.bands, num_class, image_size=32)

    elif args.network_arch == 'MambaHSI':

        from networks.MambaHSI import MambaHSI

        net = MambaHSI(in_channels=args.bands, num_classes=num_class)

    elif args.network_arch == 'MambaLG':

        from networks.mambaLG import mambaLG

        net = mambaLG(band=args.bands, num_classes=num_class, dim=64)

    elif args.network_arch == 'origin_small_batches':

        from networks.origin_small_batches import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class)

    elif args.network_arch == 'small_batches_NMF':

        from networks.small_batches_NMF import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class)

    elif args.network_arch == 'small_batches_NMF_NEW':

        from networks.small_batches_NMF_NEW import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class)

    elif args.network_arch == 'CLMGNet':
        from networks.CLMGNet import CLMGNet

        net = CLMGNet(num_class, args.bands, 4, 64)

    elif args.network_arch == 'resnet6_5ASSP_shortcutse_11_gff_F_interpolate_Ablation':
        from networks.resnet6_5ASSP_shortcutse_11_gff_F_interpolate_Ablation import ResnetGenerator

        net = ResnetGenerator(args.bands, num_class)
    elif args.network_arch == 'MACUNet':
        from networks.MACUNet import MACUNet

        net = MACUNet(args.bands, num_class)

    elif args.network_arch == 'SS3FCN':
        from networks.SS3FCN import SS3FCN

        if args.hsi_c == 'Qingyun':
            net = SS3FCN(num_class, QUH=True)
        else:
            net = SS3FCN(num_class)

    elif args.network_arch == 'SS3FCN_rad':
        from networks.SS3FCN_rad import SS3FCN

        net = SS3FCN(args.bands, num_class)

    elif args.network_arch == 'segnetm':
        from networks.segnet import segnet, segnetm

        net = segnetm(args.bands, num_class)

    elif args.network_arch == 'unetm':
        from networks.unet import unet, unetm

        # from networks.unet_ASPP import unet, unetm
        net = unetm(args.bands, num_class, use_SE=args.use_SE, use_PReLU=args.use_preluSE)
        # if args.use_mini == True:
        #     net = unetm(args.bands, num_class, use_SE = args.use_SE, use_PReLU = args.use_preluSE)
        # else:
        #     net = unet(args.bands, num_class)
    elif args.network_arch == 'FCN8':
        # from networks.FCN8 import FCN8
        from networks.FCN8_tiny import FCN8

        net = FCN8(args.bands, num_class)
    elif args.network_arch == 'DeepLabV3':
        from networks.Deeplab.deeplabv3 import DeepLabV3

        net = DeepLabV3(args.bands, num_class)
    elif args.network_arch == 'DeepLabV3_plus':
        # from networks.Deeplab.deeplabv3plus import DeepLabV3Plus
        from networks.Deeplab.deeplabv3plus_tiny import DeepLabV3Plus

        net = DeepLabV3Plus(args.bands, num_class)
        # from networks.deeplabv3_plus import DeepLab
        # net = DeepLab(args.bands, num_class)
    elif args.network_arch == 'LinkNet':
        from networks.LinkNet import LinkNet

        net = LinkNet(args.bands, num_class)
    elif args.network_arch == 'D-LinkNet':
        from networks.dinknet import DinkNet18

        net = DinkNet18(args.bands, num_class)
    elif args.network_arch == 'CNN_1D':
        from networks.CNN_1D import CNN_1D

        net = CNN_1D(args.bands, num_class)
    elif args.network_arch == 'CNN_3D':
        from networks.CNN_3D import CNN_3D

        net = CNN_3D(args.bands, num_class)
    elif args.network_arch == 'FreeNet':
        from networks.FreeNet import FreeNet

        config = dict(
            in_channels=args.bands,
            num_classes=num_class,
            block_channels=(96, 128, 192, 256),
            num_blocks=(1, 1, 1, 1),
            inner_dim=128,
            reduction_ratio=1.0, )
        net = FreeNet(config)
        # net = FreeNet(args.bands, num_class)

    else:
        raise NotImplementedError('required parameter not found in dictionary')

    init_weights(net, init_type=args.init_weights)
    if args.pretrained_weights is not None:
        load_weights(net, args.pretrained_weights)
        print('Completed loading pretrained network weights')

    net.to(device)

    optimizer = optim.Adam(net.parameters(), lr=args.learning_rate)  # Adam moren:1e-3   优化器
    # optimizer = optim.SGD(net.parameters(), lr = args.learning_rate) #Adam moren:1e-3

    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50,100]) #xian bugai [10,30,50,80] [50,100,200]
    # scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9) #指数
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=1 / math.e, patience=3,verbose=True, min_lr=1e-6)
    # 自适应调整：当误差或准确率达变化很小时调整学习率
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)  #
    # scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=0)
    '''错误的写法：
    lr_scheduler =
    optimizer =
    因该是：

    '''

    trainloss = []
    valloss = []
    bestmiou = 0
    bestoa = 0
    bestaa = 0
    bestmds = 0
    bestmIOUepoch = 0
    bestOAepoch = 0
    bestaaepoch = 0
    bestmdsepoch = 0
    path = args.network_bestMiou_weights_path
    path = os.path.dirname(path)
    os.makedirs(path, exist_ok=True)


    def compute_within_class_distance(x, labels, class_centers):
        """
        计算批次中所有像素点与对应类别中心特征的余弦类内距离。

        参数:
        x: torch.Tensor, 形状为 (b, c, h, w)，输入特征。
        labels: torch.Tensor, 形状为 (b, h, w)，对应像素点的类别标签。
        class_centers: torch.Tensor, 形状为 (num_classes, c)，每个类别的中心特征。

        返回:
        within_class_distances: torch.Tensor, 形状为 (n_pixels,)，每个像素点的类内距离（弧度）。
        """
        # 展平数据与标签
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c)  # (b*h*w, c)
        labels_flat = labels.view(-1)  # (b*h*w,)

        # 筛选有效像素（非背景）
        valid_mask = labels_flat > 0  # 假设0为背景类别
        x_valid = x_flat[valid_mask]  # 仅保留有效像素的特征
        labels_valid = labels_flat[valid_mask]  # 仅保留有效像素的标签

        # 获取对应类别的中心特征
        class_centers_selected = class_centers[labels_valid]  # (n_valid_pixels, c)

        # 计算点积
        dot_products = torch.sum(x_valid * class_centers_selected, dim=1)  # (n_valid_pixels,)

        # 计算范数
        x_norms = torch.norm(x_valid, p=2, dim=1)  # (n_valid_pixels,)
        center_norms = torch.norm(class_centers_selected, p=2, dim=1)  # (n_valid_pixels,)

        # 计算余弦相似度
        cosine_similarity = dot_products / (x_norms * center_norms + 1e-10)   # 此时值域是【-1，1】

        # 修正数值范围
        cosine_similarity_clamped = torch.clamp(cosine_similarity, -1.0 + 1e-6, 1.0 - 1e-6)

        # 计算角度（弧度）
        angles = torch.arccos(cosine_similarity_clamped)  # 前面有负值，必须转化为弧度

        return angles


    def compute_within_and_between_distances(x, labels, class_centers, background_label=0):
        """
        类内：像素与自身类别中心的余弦角度（弧度）
        类间：像素与非自身类别中心的倒数距离 (1/d)，不计算背景中心
        """
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c)  # (b*h*w, c)
        labels_flat = labels.view(-1)  # (b*h*w,)

        # 只保留非背景像素
        valid_mask = labels_flat != background_label
        x_valid = x_flat[valid_mask]  # (n_valid_pixels, c)
        labels_valid = labels_flat[valid_mask]

        # ==== 一次性计算范数 ====
        x_norm = torch.norm(x_valid, p=2, dim=1)  # (n_pixels,)
        center_norms = torch.norm(class_centers, p=2, dim=1)  # (num_classes,)

        # ========= 类内 =========
        centers_intra = class_centers[labels_valid]  # (n_pixels, c)
        c_norm = center_norms[labels_valid]  # (n_pixels,)

        dot_intra = torch.sum(x_valid * centers_intra, dim=1)  # 点积
        cos_intra = dot_intra / (x_norm * c_norm + 1e-10)
        cos_intra = torch.clamp(cos_intra, -1.0 + 1e-6, 1.0 - 1e-6)
        angles_intra = torch.arccos(cos_intra)  # 类内角度 (n_pixels,)

        # ========= 类间 =========
        # 单位化（用上面一次性算好的范数）
        x_unit = x_valid / (x_norm.unsqueeze(1) + 1e-10)
        centers_unit = class_centers / (center_norms.unsqueeze(1) + 1e-10)

        cosine_all = torch.mm(x_unit, centers_unit.t())  # (n_pixels, num_classes)
        cosine_all = torch.clamp(cosine_all, -1.0 + 1e-6, 1.0 - 1e-6)
        angles_all = torch.arccos(cosine_all)

        # 屏蔽自身类别 & 背景列
        pixel_idx = torch.arange(x_valid.size(0), device=labels.device)
        angles_all[pixel_idx, labels_valid] = float('inf')
        angles_all[:, background_label] = float('inf')

        between_inv = 1.0 / (angles_all + 1e-6)  # 倒数形式

        return angles_intra, between_inv

    def compute_between_class_distances(class_centers):
        """
        计算所有类别之间的类间余弦距离（弧度）。

        参数:
        class_centers: torch.Tensor, 形状为 (num_classes, c)，每个类别的中心特征。

        返回:
        between_class_distances: torch.Tensor, 形状为 (num_classes, num_classes)，类别之间的余弦距离矩阵（弧度）。
        """
        # 计算类别中心的点积
        dot_products = torch.matmul(class_centers, class_centers.T)  # (num_classes, num_classes)

        # 计算每个类别中心的范数
        norms = torch.norm(class_centers, p=2, dim=1, keepdim=True)  # (num_classes, 1)
        norm_matrix = norms @ norms.T  # 外积生成范数矩阵 (num_classes, num_classes)

        # 计算余弦相似度
        cosine_similarity = dot_products / (norm_matrix + 1e-10)

        # 修正数值范围
        cosine_similarity_clamped = torch.clamp(cosine_similarity, -1.0 + 1e-6, 1.0 - 1e-6)

        # 计算余弦距离（弧度）
        between_class_distances = torch.arccos(cosine_similarity_clamped)  # (num_classes, num_classes)

        return between_class_distances


    def compute_loss_with_class_distances(labels, between_class_distances, background_label=0):
        """
        使用所有类间距离直接叠加计算损失（不涉及类内距离）。

        参数:
        labels: torch.Tensor, 形状为 (n_valid_pixels,)，每个像素点的类别标签。
        between_class_distances: torch.Tensor, 形状为 (num_classes, num_classes)，类别之间的余弦距离矩阵。
        background_label: int, 表示背景的类别标签（默认值为0）。

        返回:
        loss_contribution: torch.Tensor, 类间距离对损失的贡献值。
        """
        # 筛选非背景像素
        valid_mask = labels != background_label
        valid_labels = labels[valid_mask].cuda()

        # 获取有效像素对应的类间距离矩阵
        valid_distances = between_class_distances[valid_labels]  # (n_valid_pixels, num_classes)

        # 自身距离置为无穷大，避免影响损失计算
        valid_distances.scatter_(1, valid_labels.view(-1, 1), float('inf'))

        # 累积所有有效像素的类间距离贡献
        loss_contribution = torch.sum(1 / (valid_distances + 1e-6))
        # loss_contribution = torch.exp(-valid_distances).sum()

        return loss_contribution

    # 余弦相似度
    if args.network_arch == 'small_batches' or args.network_arch == 'small_batches_mamba':
        if args.patch_based:
            class CJC_Loss(nn.Module):
                def __init__(self, num_classes, embedding_size):
                    super(CJC_Loss, self).__init__()
                    self.embedding_size = embedding_size
                    self.weightcenters = nn.Parameter(torch.normal(0, 1, (num_classes, embedding_size)))

                # 约束了两个东西，首先是一个patch内约束到中心点，然后就是整张图上所有类别一致的像素点之间的约束
                def forward(self, x, labels, outputs, celoss):  # x是降维之后的图，labels是targets
                    batch_size = x.size(0)
                    angles = compute_within_class_distance(x, labels, self.weightcenters)
                    ####################################################
                    final_loss = angles.sum()
                    ####################################################
                    loss = final_loss / (batch_size*1024)
                    return loss
        else:
            class CJC_Loss(nn.Module):
                def __init__(self, num_classes, embedding_size):
                    super(CJC_Loss, self).__init__()
                    self.embedding_size = embedding_size
                    self.classescenters = nn.Parameter(torch.randn(num_classes, embedding_size))

                # 约束了两个东西，首先是一个patch内约束到中心点，然后就是整张图上所有类别一致的像素点之间的约束
                def forward(self, x, labels):  # x是降维之后的图，labels是targets
                    # batch_size = x.size(0)
                    ########################类内、类间############################
                    # angles = compute_within_class_distance(x, labels, self.classescenters)
                    angles_intra, angles_inter = compute_within_and_between_distances(x, labels, self.classescenters)
                    angles_inter = angles_inter.mean(dim=1)
                    # angles = angles_intra + angles_inter
                    angles = angles_intra + 2*angles_inter
                    # 每个像素点和对应中心的余弦距离之和（弧度）
                    # loss = angles.sum()
                    loss = angles.mean()
                    ########################类内、类间############################
                    return loss
                    # return loss, loss_class_distances / batch_size

    elif args.network_arch == 'MsGsFNet':
        if args.patch_based:
            class CategoryConsistencyLoss(nn.Module):
                def __init__(self, num_classes, embedding_size):
                    super(CategoryConsistencyLoss, self).__init__()
                    self.num_classes = num_classes
                    self.embedding_size = embedding_size
                    self.weightcenters = nn.Parameter(torch.normal(0, 1, (num_classes, embedding_size)))

                # 约束了两个东西，首先是一个patch内约束到中心点，然后就是整张图上所有类别一致的像素点之间的约束
                def forward(self, x, labels, outputs, celoss):  # x是band weights，labels是targets
                    if len(x.size()) == 1:
                        x = x.unsqueeze(0)
                    batch_size = x.size(0)
                    ####################################################
                    # 首先计算x和weightcenters的范数
                    x_norm = torch.norm(x, p=2, dim=1, keepdim=True)  # x的L2范数, 形状为(batch_size, 1)
                    weightcenters_norm = torch.norm(self.weightcenters, p=2, dim=1,
                                                    keepdim=True)  # weightcenters的L2范数, 形状为(num_classes, 1)

                    # 将x_norm扩展到(batch_size, num_classes)
                    x_norm_expand = x_norm.squeeze(dim=1).squeeze(dim=1).expand(batch_size, self.num_classes).t()

                    # 将weightcenters_norm扩展到(batch_size, num_classes)
                    weightcenters_norm_expand = weightcenters_norm.expand(self.num_classes, batch_size).t()
                    x = x.view(batch_size, -1)
                    # 计算x和weightcenters之间的点积
                    cosine_similarity = torch.mm(x, self.weightcenters.t()) / (
                            x_norm_expand.t() * weightcenters_norm_expand + 1e-10)  # 避免除以0

                    # 计算余弦距离 (1 - 余弦相似度)
                    cosine_distance = 1 - cosine_similarity
                    dist_metric = cosine_distance
                    ####################################################

                    dist = dist_metric[range(batch_size), labels]  # 在这行代码中，range(batch_size)是行的索引，labels是列的索引。这也说明了对于这个代码，labels是每个样本的标签值。
                    # labels中元素值是1到num_classes，但一共有batch_size个这样的元素
                    loss = dist.clamp(1e-12, 1e+12).sum() / batch_size
                    return loss
        else:
            class CategoryConsistencyLoss(nn.Module):
                def __init__(self, num_classes, embedding_size):  # num_classes=args.num_class, embedding_size=args.bands
                    super(CategoryConsistencyLoss, self).__init__()
                    self.num_classes = num_classes
                    self.embedding_size = embedding_size
                    self.weightcenters = nn.Parameter(torch.normal(0, 1, (num_classes, embedding_size)))  # 既可以理解为每个类别的通道权重，也可以理解为每个类别的通道反射值（那么就是另外一种创新了）

                def forward(self, x, labels, outputs, celoss):  # x是band weights，labels是targets
                    if len(x.size()) == 1:
                        x = x.unsqueeze(0)
                    batch_size = x.size(0)
                    # 这里的expand也类似于广播机制
                    ####################################################
                    # 首先计算x和weightcenters的范数
                    x_norm = torch.norm(x, p=2, dim=1, keepdim=True)  # x的L2范数, 形状为(batch_size, 1)
                    weightcenters_norm = torch.norm(self.weightcenters, p=2, dim=1,
                                                    keepdim=True)  # weightcenters的L2范数, 形状为(num_classes, 1)

                    # 将x_norm扩展到(num_classes, batch_size)
                    x_norm_expand = x_norm.squeeze(dim=1).squeeze(dim=1).expand(batch_size, self.num_classes).t()

                    # 将weightcenters_norm扩展到(batch_size, num_classes)
                    weightcenters_norm_expand = weightcenters_norm.expand(self.num_classes, batch_size).t()
                    x = x.view(batch_size, -1)
                    # 计算x和weightcenters之间的点积
                    cosine_similarity = torch.mm(x, self.weightcenters.t()) / (
                                x_norm_expand.t() * weightcenters_norm_expand + 1e-10)  # 避免除以0

                    # 计算余弦距离 (1 - 余弦相似度)
                    cosine_distance = 1 - cosine_similarity
                    # cosine_similarity = torch.clamp(cosine_similarity, -1.0+1e-6, 1.0-1e-6)
                    # cosine_distance = torch.arccos(cosine_similarity)
                    dist_metric = cosine_distance
                    ####################################################
                    labels = labels.to(dist_metric.device)
                    # print(dist_metric.shape)   torch.Size([32, 23])
                    # print(labels.shape)        torch.Size([32, 1024])
                    selected_values = torch.gather(dist_metric, 1, labels)  # 取出 labels 的第一行，这是一组 1024 个索引值。
                    # 用这 1024 个索引值去 dist_metric 的第一行中取对应的值。
                    # 将取出的 1024 个值放在结果矩阵 selected_values 的第一行。
                    final_sum_per_sample = selected_values.sum(dim=1)
                    # dist = dist_metric
                    loss = final_sum_per_sample.clamp(1e-12, 1e+12).sum() / batch_size
                    return loss
    ###################################################
    if args.network_arch == 'small_batches' or args.network_arch == 'small_batches_mamba':
        if args.hsi_c == 'rad':
            embedding_size = 64
        else:
            embedding_size = args.inner_nc
        CJC_criterion = CJC_Loss(num_classes=args.num_class, embedding_size=embedding_size)
        CJC_criterion = CJC_criterion.cuda()
        CJC_Loss_paras_group = [{'params': CJC_criterion.parameters(), 'weight_decay': args.weight_decay}]
        optimizer_CJC = torch.optim.SGD(CJC_Loss_paras_group, args.lr,
                                       momentum=args.momentum, nesterov=True)
    elif args.network_arch == 'CLMGNet':
        embedding_size = args.bands
        CJC_criterion = CategoryConsistencyLoss(num_classes=args.num_class, embedding_size=embedding_size)
        CJC_criterion = CJC_criterion.cuda()
        categotyconsistencyloss_paras_group = [{'params': CJC_criterion.parameters(), 'weight_decay': args.weight_decay}]
        optimizer_CJC = torch.optim.SGD(categotyconsistencyloss_paras_group, args.lr,
                                       momentum=args.momentum, nesterov=True)
    elif args.network_arch == 'MsGsFNet':
        if args.hsi_c == 'rad':
            embedding_size = 64
        else:
            embedding_size = 256
        CJC_criterion = CategoryConsistencyLoss(num_classes=args.num_class, embedding_size=embedding_size)
        CJC_criterion = CJC_criterion.cuda()
        categotyconsistencyloss_paras_group = [{'params': CJC_criterion.parameters(), 'weight_decay': args.weight_decay}]
        optimizer_CJC = torch.optim.SGD(categotyconsistencyloss_paras_group, args.lr,
                                       momentum=args.momentum, nesterov=True)
    else:
        CJC_criterion = None
    ###################################################
    # directoryoa = os.path.dirname(args.network_bestoa_weights_path)
    # pattern = os.path.join(directoryoa, '*_[0-9]*.pt')
    # files_to_delete = glob.glob(pattern)
    # for file_path in files_to_delete:
    #     try:
    #         os.remove(file_path)
    #         print(f'Successfully deleted: {file_path}')
    #     except OSError as e:
    #         print(f'Error deleting {file_path}: {e.strerror}')
    #
    # directorymiou = os.path.dirname(args.network_weights_path)
    # pattern = os.path.join(directorymiou, '*_[0-9]*.pt')
    # files_to_delete = glob.glob(pattern)
    # for file_path in files_to_delete:
    #     try:
    #         os.remove(file_path)
    #         print(f'Successfully deleted: {file_path}')
    #     except OSError as e:
    #         print(f'Error deleting {file_path}: {e.strerror}')

    for epoch in range(args.epochs):

        train(epoch)
        if args.patch_based:
            scores, loss, classes = val(epoch)
        else:
            scores, loss, classes = val(epoch)
            if classes == args.num_class - 1:
                Overall_accuracy = scores[0]
                Average_Accuracy = scores[1]
                Mean_IOU = scores[2]
                Mean_DICE_score = scores[3]
                FWIOU = scores[-1]

            elif classes == args.num_class:
                FWIOU = scores[-1]
                if args.hsi_c == 'rad':
                    Overall_accuracy = scores[0]
                    Average_Accuracy = scores[6][:5].sum() / (classes - 1)
                    # Average_Accuracy = scores[1]
                    Mean_IOU = scores[4][:5].sum() / (classes - 1)
                    # Mean_IOU = scores[2]
                    # Mean_DICE_score = scores[3]
                    Mean_DICE_score = scores[5][:5].sum() / (classes - 1)
                else:
                    Overall_accuracy = scores[0]
                    Average_Accuracy = scores[6][1:].sum() / (classes - 1)
                    # Average_Accuracy = scores[1]
                    Mean_IOU = scores[4][1:].sum() / (classes - 1)
                    # Mean_IOU = scores[2]
                    # Mean_DICE_score = scores[3]
                    Mean_DICE_score = scores[5][1:].sum() / (classes - 1)
            print('Overall acc  = {:.3f}, MPCA = {:.3f}, mIOU = {:.3f}'.format(Overall_accuracy, Average_Accuracy, Mean_IOU))
        # scheduler.step(loss)

        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d %H:%M:%S")
        print("The weights occur time:", current_time)
        print('The best mIOU is', bestmiou)
        print('The best mIOU epoch is', bestmIOUepoch)
        print('The best oa is', bestoa)
        print('The best oa epoch is', bestOAepoch)
        print('The best aa is', bestaa)
        print('The best aa epoch is', bestaaepoch)
        print('The best mds is', bestmds)
        print('The best mds epoch is', bestmdsepoch)
        # os.makedirs(args.network_Miou_weights_path, exist_ok=True)
        # if mIOU > bestmiou:
        #     if mIOU >= 0.620 and args.hsi_c == 'rad':
        #         save_path = f'{args.network_weights_path}_{epoch}.pt'
        #         torch.save(net.state_dict(), save_path)
        #         bestmiou = bestmiou
        #         bestmIOUepoch = bestmIOUepoch
        #         print('The best mIOU has not changed')
        #     else:
        #         bestmiou = mIOU
        #         bestmIOUepoch = epoch
        #         save_path = f'{args.network_weights_path}_{epoch}.pt'
        #         torch.save(net.state_dict(), save_path)
        #         print('The best mIOU has changed')
        # if oa > bestoa:
        #     bestoa = oa
        #     bestOAepoch = epoch
        #     print('The best oa has changed')
        #     save_path = f'{args.network_bestoa_weights_path}_{epoch}.pt'
        #     torch.save(net.state_dict(), save_path)
        if args.patch_based:
            if Overall_accuracy > bestoa:
                bestoa = Overall_accuracy
                bestOAepoch = epoch
                torch.save(net.state_dict(), args.network_bestoa_weights_path)
            if Average_Accuracy > bestaa:
                bestaa = Average_Accuracy
                bestaaepoch = epoch
                torch.save(net.state_dict(), args.network_bestaa_weights_path)
        else:
            if Overall_accuracy > bestoa:
                bestoa = Overall_accuracy
                bestOAepoch = epoch
                torch.save(net.state_dict(), args.network_bestoa_weights_path)
                if args.network_arch == 'small_batches_mamba':
                    torch.save(CJC_criterion.state_dict(), args.CJC_criterion_bestoa_weights_path)
            if Mean_IOU > bestmiou:
                bestmiou = Mean_IOU
                bestmIOUepoch = epoch
                torch.save(net.state_dict(), args.network_bestMiou_weights_path)
                if args.network_arch == 'small_batches_mamba':
                    torch.save(CJC_criterion.state_dict(), args.CJC_criterion_bestMiou_weights_path)
            if Average_Accuracy > bestaa:
                bestaa = Average_Accuracy
                bestaaepoch = epoch
                torch.save(net.state_dict(), args.network_bestaa_weights_path)
                if args.network_arch == 'small_batches_mamba':
                    torch.save(CJC_criterion.state_dict(), args.CJC_criterion_bestaa_weights_path)
            if Mean_DICE_score > bestmds:
                bestmds = Mean_DICE_score
                bestmdsepoch = epoch
                torch.save(net.state_dict(), args.network_bestmds_weights_path)
                if args.network_arch == 'small_batches_mamba':
                    torch.save(CJC_criterion.state_dict(), args.CJC_criterion_bestmds_weights_path)
        scheduler.step()  # 调整学习率
    print(datetime.now())
