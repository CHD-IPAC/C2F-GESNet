from test_XiongAn import test_model
# from test_XiongAn_GiG import test_model
# from test_XiongAn_tsne import test_model
# from test_XiongAn_only_CNN import test_model
import os

# patch_based = True
patch_based = False
# save_the_pred_img = True
save_the_pred_img = False

if patch_based:
    rate_patchbased = 0.1
else:
    rate_patchbased = None

model = 'small_batches_mamba'

# model = 'segnetm'
# model = 'SS3FCN'
# model = 'FullyContNet'
# model = 'MsGsFNet'

# model = 'GiG'
# model = 'LG_GCN'

# model = 'GSCVIT'
# model = 'DBCTNet'

# model = 'MambaHSI'
# model = 'MambaLG'

# dataset = 'HongHu'
# dataset = 'LongKou'
# dataset = 'HanChuan'
dataset = 'Qingyun'

# dataset = 'Tangdaowan'
# dataset = 'Pingan'
# dataset = 'rad'

# SLIC_SCALE = '3'
# SLIC_SCALE = '4'
# SLIC_SCALE = '5'
# SLIC_SCALE = '6'
# SLIC_SCALE = '8'
# SLIC_SCALE = '10'
# SLIC_SCALE = '12'

# SLIC_SCALE = '11'  # 用GiG与LG_GCN时，这里必须按顺序
# SLIC_SCALE = '15'
# SLIC_SCALE = '20'
SLIC_SCALE = '25'

# SLIC_SCALE = '30'

# SLIC_SCALE = 'Graph_3'
# SLIC_SCALE = 'Graph_4'
# SLIC_SCALE = 'Graph_5'
# SLIC_SCALE = 'Graph_6'
# SLIC_SCALE = 'Graph_8'
# SLIC_SCALE = 'Graph_10'
# SLIC_SCALE = 'Graph_12'


# rate_trainset = '40'
# rate_trainset = '35'
# rate_trainset = '30'
rate_trainset = '25'
# rate_trainset = '20'
# rate_trainset = '15'
# rate_trainset = '10'
# rate_trainset = '5'

if dataset == 'HongHu':
    bands = 270
    num_class = 23
    inner_nc = 64
    window_size = 16
    head1 = 2  # must be （int）**2
    head2 = 2  # must be （int）**2
    sp_mlp1 = 1
    sp_mlp2 = 0.5
    kernel = [15, 5]
    weight_key = 9
elif dataset == 'LongKou':
    bands = 270
    num_class = 10
    inner_nc = 64
    window_size = 16
    head1 = 2  # must be （int）**2
    head2 = 2  # must be （int）**2
    sp_mlp1 = 1
    sp_mlp2 = 0.5
    kernel = [15, 5]
    weight_key = 9
elif dataset == 'HanChuan':
    bands = 274
    num_class = 17
    inner_nc = 64
    window_size = 16
    head1 = 2  # must be （int）**2
    head2 = 2  # must be （int）**2
    sp_mlp1 = 1
    sp_mlp2 = 0.5
    kernel = [15, 5]
    weight_key = 9
elif dataset == 'rad':
    bands = 51
    num_class = 6
    inner_nc = 256
elif dataset == 'Tangdaowan':
    bands = 176
    num_class = 19
    inner_nc = 64
    window_size = 44
    head1 = 16  # must be （int）**2
    head2 = 16  # must be （int）**2
    sp_mlp1 = 8
    sp_mlp2 = 4
    kernel = [15, 5]
    weight_key = 11
elif dataset == 'Qingyun':
    bands = 176
    num_class = 7
    inner_nc = 64
    window_size = 16
    head1 = 2  # must be （int）**2
    head2 = 2  # must be （int）**2
    sp_mlp1 = 1
    sp_mlp2 = 0.5
    kernel = [15, 5]
    weight_key = 9
elif dataset == 'Pingan':
    bands = 176
    num_class = 11
    inner_nc = 64
    window_size = 22
    head1 = 16  # must be （int）**2
    head2 = 16  # must be （int）**2
    sp_mlp1 = 0.5
    sp_mlp2 = 0.5
    kernel = [15, 5]
    weight_key = 11


# 四个权重文件路径
weight_files = {
    # 'best_oa': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestoa_//{}//{} in rate of {}.pt'.format(dataset, model, rate_trainset),
    'best_miou': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestMiou_//{}//83.84{} in rate of {}.pt'.format(dataset, model, rate_trainset),
    # 'best_miou': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights_sp//_bestMiou_//{}//{} in rate of {}.pt'.format(dataset, model, rate_trainset),
    # 'best_aa': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestaa_//{}//{} in rate of {}.pt'.format(dataset, model, rate_trainset),
    # 'best_mds': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestmds_//{}//{} in rate of {}.pt'.format(dataset, model, rate_trainset)
}
CJC_criterion_weights_path = {
    # 'best_oa': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestoa_//{}//{} in rate of {}.pt'.format(dataset, 'CJC_criterion', rate_trainset),
    'best_miou': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestMiou_//{}//83.84{} in rate of {}.pt'.format(dataset, 'CJC_criterion', rate_trainset),
    # 'best_miou': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights_sp//_bestMiou_//{}//{} in rate of {}.pt'.format(dataset, model, rate_trainset),
    # 'best_aa': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestaa_//{}//{} in rate of {}.pt'.format(dataset, 'CJC_criterion', rate_trainset),
    # 'best_mds': '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//_bestmds_//{}//{} in rate of {}.pt'.format(dataset, 'CJC_criterion', rate_trainset)
}
results = []

for key, weight_path in weight_files.items():
    if key == 'best_miou' and save_the_pred_img:
        save_pred = True
    else:
        save_pred = False
    print(f'\033[1;33mTesting {key} with weight file: {weight_path}\033[0m')
    Overall_accuracy, Average_Accuracy, Mean_IOU, Mean_DICE_score, FWIOU = test_model(weight_path, model, dataset, bands, num_class, rate_trainset, save_pred, patch_based, rate_patchbased, inner_nc, window_size, head1, head2, CJC_criterion_weights_path[key], sp_mlp1, sp_mlp2, kernel, weight_key, SLIC_SCALE)
    result = {
        'file_name': weight_path,
        'test_case': key,
        'Overall_accuracy': float(Overall_accuracy),
        'Average_Accuracy': float(Average_Accuracy),
        'Mean_IOU': float(Mean_IOU),
        'Mean_DICE_score': float(Mean_DICE_score),
        'FWIOU': float(FWIOU)
    }
    results.append(result)


# # 先清空结果txt
if not save_the_pred_img:
    output_file = '//media/ubuntu/2ad0bba9-bef3-4ad8-b5ea-812c019ea962//zwq//oold//pretrainedweights//rad//The results of {} in {} with rate of {}'.format(model, dataset, rate_trainset)
    # 打开文件并清空内容
    with open(output_file, 'w') as f:
        pass  # pass 表示什么也不做，即清空文件
    print(f"文件 '{output_file}' 已成功清空。")
    # 将结果保存到文件
    with open(output_file, 'w') as f:
        for result in results:
            f.write(f"Test Case: {result['test_case']}\n")
            f.write(f"File: {result['file_name']}\n")
            f.write(f"Overall_accuracy: {result['Overall_accuracy']}\n")
            f.write(f"Average_Accuracy: {result['Average_Accuracy']}\n")
            f.write(f"Mean_IOU: {result['Mean_IOU']}\n")
            f.write(f"Mean_DICE_score: {result['Mean_DICE_score']}\n")
            f.write(f"FWIOU: {result['FWIOU']}\n\n")

    print(f"Results saved to {output_file}")
