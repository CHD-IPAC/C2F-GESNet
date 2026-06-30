#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  3 17:12:08 2019

@author: aneesh
"""

import os
import os.path as osp
import numpy as np

from skimage import io
from PIL import Image


def create_splits(fold_file, loc, size_chips, rad, labels, mask, rate, Horizon, Vertically, Transpose, save_name, is_training=True):
    # os.makedirs(loc, exist_ok=True)  # loc是地址osp.join('WHU-Hi-HongHu', 'Image32_step_patch')
    # os.makedirs(osp.join(loc, 'RGB'), exist_ok = True)
    # os.makedirs(osp.join(loc, 'Labels'), exist_ok = True)  # 看Labels文件夹是否存在
    # os.makedirs(osp.join(loc, 'superpixels\img'), exist_ok=True)
    # os.makedirs(osp.join(loc, 'HSI-ref'), exist_ok = True)

    print('Starting chip making now')

    # trainfile = open(osp.join(loc, 'train.txt'), 'w')
    # testfile = open(osp.join(loc, 'test.txt'), 'w')

    # x_arr, y_arr, _ = labels.shape
    # print(labels.shape)

    x_arr, y_arr, _ = rad.shape
    print(rad.shape)

    # for xx in range(0, x_arr - size_chips//2, size_chips):  # 创建了一个从0开始、步长为size_chips的等差数列
    #     for yy in range(0, y_arr - size_chips//2, size_chips):   # y_arr - size_chips//2, size_chips可能是为了确保在进行图像分块时，不会超出原始图像的边界
    #                                                              # yy 将不会取到 y_arr - size_chips//2。这是因为 range() 函数创建的范围是左闭右开的，即不包括终止值。
    for xx in range(0, x_arr, size_chips):  # 创建了一个从0开始、步长为size_chips的等差数列
        for yy in range(0, y_arr, size_chips):
            mask_patch = mask[xx:xx + 32, yy:yy + 32]
            if mask_patch.any():   # 存在至少一个非零或 True 的元素
                if Horizon:
                    name = 'image_{}_{}_Horizon'.format(xx, yy)
                elif Vertically:
                    name = 'image_{}_{}_Vertically'.format(xx, yy)
                elif Transpose:
                    name = 'image_{}_{}_Transpose'.format(xx, yy)
                else:
                    name = 'image_{}_{}'.format(xx, yy)
                # name = 'image_{}_{}.tif'.format(xx, yy)     # 这是保存原图（rgb）一小块时的格式
                # rgb_temp = rgb[xx:xx + size_chips, yy:yy + size_chips]
                # rgb_temp = Image.fromarray(rgb_temp) #实现array到image的转换

                hsi_rad_temp = rad[xx:xx + size_chips, yy:yy + size_chips,:]
                # hsi_ref_temp = ref[xx:xx + size_chips, yy:yy + size_chips,:]

                labels_temp = labels[xx:xx + size_chips,
                              yy:yy + size_chips]  # 长是从xx到xx + size_chips，因为yy不会取到 y_arr - size_chips//2所以不会超出图片范围

                labels_temp = Image.fromarray(labels_temp.astype(np.uint8))  # 它接受一个NumPy数组作为输入，并返回相应的PIL图像对象

                # rgb_temp.save(osp.join(loc, 'RGB', name + '.tif'))
                labels_temp.save(osp.join(loc, 'superpixels//{}%//labels'.format(int(rate * 100)), name + '.tif'))  # ,是有上下级关系，+是名字连接在一起
                np.save(osp.join(loc, 'superpixels//{}%//img'.format(int(rate * 100)), name), hsi_rad_temp)   # 这个是保存切割的原图
                if save_name and is_training:
                    with open('//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//{}//Image32_step_patch//{}percent_train_aug1.txt'.format(fold_file, int(rate * 100)), 'a') as file:
                        file.write(name + '\n')
                # test1 = Image.fromarray(hsi_rad_temp)
                # test1.save(osp.join(loc, 'HSI-rad1', name))
                # np.save(osp.join(loc, 'HSI-ref', name), hsi_ref_temp)

                # trainfile.write("%s\n" % name)
                #
                # if (xx%size_chips == 0 and yy%size_chips == 0):
                #     testfile.write("%s\n" % name)

    # trainfile.close()
    # testfile.close()

    print('Stopping chip making now')


if __name__ == "__main__":
    folder_dir = 'G:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Collection'  # path to full files

    # image_rgb = io.imread(osp.join(folder_dir, 'farm_roi.tif'))[44:,38:]#(1973,3975,3)->(1920,3968,3)

    image_hsi_rad = io.imread(osp.join(folder_dir, 'WHU-Hi-HongHu.TIF'))
    image_hsi_rad = np.transpose(image_hsi_rad, [1, 2, 0])[12:, 27:, :]
    # image_hsi_rad = (image_hsi_rad - np.min(image_hsi_rad)) / (np.max(image_hsi_rad) - np.min(image_hsi_rad))   # 超像素的时候用，做个预处理
    # image_hsi_rad = image_hsi_rad[12:, 27:, :]
    # image_hsi_ref = io.imread(osp.join(folder_dir, 'image_hsi_reflectance.tif'))#(51,1973,3975)->(1920,3968,51)
    # image_hsi_ref = np.transpose(image_hsi_ref, [1,2,0])[53:,7:,:]
    # HongHu是940*475 切割完应该是[928, 448, :]
    labels = io.imread(osp.join(folder_dir, 'label.tif'))[12:, 27:, :]  # 从第12行到最后一行，从第27列到最后一列，以及所有的通道
                                                                       # 这是因为原始的高宽整除不了，所以裁掉一块
    mask = np.ones((labels.shape[0], labels.shape[1]), dtype=bool)
    ###############################################################################
    #
    # # image1_rgb = image_rgb[:,:1600]#取 0-1728列
    # image1_rad = image_hsi_rad[:,:1600,:]
    # # image1_ref = image_hsi_ref[:,:1728,:]
    # image1_labels = labels[:,:1600,:]

    # image1_rgb = image_rgb[:,:1600]#取 0-1728列
    image1_rad = image_hsi_rad[:, :, :]
    # image1_ref = image_hsi_ref[:,:1728,:]
    image1_labels = labels[:, :, :]

    create_splits(loc='E:\Something\oold-take new loss-XiongAn-master_noleft_concision_two 7×7s\WHU-Hi-HongHu\Image32_step_patch',
                  size_chips=32,
                  rad=image1_rad,
                  labels=image1_labels,
                  save_name=1,
                  mask=mask, Horizon=False, Vertically=False, Transpose=False)

# ###############################################################################
#
#     # image1_rgb = image_rgb[:,1600:2112]
#     image1_rad = image_hsi_rad[:,1600:2112,:]
#     # image1_ref = image_hsi_ref[:,1728:2240,:]
#     image1_labels = labels[:,1600:2112,:]
#
#     create_splits(loc = osp.join('XiongAn', 'Image64', 'Data-mid'),
#                   size_chips = 64,
#                   # rgb = image1_rgb,
#                   rad = image1_rad,
#                   # ref = image1_ref,
#                   labels = image1_labels
#                   )
#
# ###############################################################################
#
#
#     # image1_rgb = image_rgb[:,2112:]
#     image1_rad = image_hsi_rad[:,2112:,:]
#     image1_labels = labels[:,2112:,:]
#
#
#     create_splits(loc = osp.join('XiongAn', 'Image64', 'Data-right'),
#                   size_chips = 64,
#                   # rgb = image1_rgb,
#                   rad = image1_rad,
#                   # ref = image1_ref,
#                   labels = image1_labels
#                   )
#
# ###############################################################################
