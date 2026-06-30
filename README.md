# [C2F-GESNet: Synergizing Global Dynamics and Local Topology for UAV-H2 Imagery Classification via a Coarse-to-Fine Framework](https://ieeexplore.ieee.org/abstract/document/11573074)

Wenqing Zhou, Lin Bai, Danni Xue, Yunqi Zhang, Lekang Lu and Meng Hui
___________

The code in this toolbox implements C2F-GESNet. More specifically, it is detailed as follows.

![alt text](./Overall.png)

Citation
---------------------

**Please kindly cite the papers if this code is useful and helpful for your research.**

    @ARTICLE{11573074,
    author={Zhou, Wenqing and Bai, Lin and Xue, Danni and Zhang, Yunqi and Lu, Lekang and Hui, Meng},
    journal={IEEE Transactions on Geoscience and Remote Sensing}, 
    title={C2F-GESNet: Synergizing Global Dynamics and Local Topology for UAV-H2 Imagery Classification via a Coarse-to-Fine Framework}, 
    year={2026},
    volume={},
    number={},
    pages={1-1},
    keywords={Modeling;Pixel;Autonomous aerial vehicles;Training;Hyperspectral imaging;Image classification;Memory;Convolution;Architecture;Computer architecture;UAV-H2 Imagery Classification;Graph Neural Networks;Dynamic Convolution;Spatial-Spectral Fusion},
    doi={10.1109/TGRS.2026.3705443}}
    
System-specific notes
---------------------
The codes of networks were tested using PyTorch 2.3.1+cu121 with Python 3.10 on Ubuntu system.

And the network implementation also relies on a custom SSM library built upon ViM (Vision Mamba) (users may also substitute it with their own Mamba models), alongside the Natten (Neighborhood Attention) library.

How to use it?
---------------------

This project serves as an extension of our previous work, [MsGsFNet](https://github.com/CHD-IPAC/MsGsFNet), which provides the foundational regular data. To generate the final dataset required for network training and testing, users need to execute the `NEW_make_aug_superpixels_batches.py` script provided in this repository. This script takes the regular data from MsGsFNet, integrates it with the graph data, and outputs the complete dataset (containing both regular and graph data) into a newly created directory named `superpixels`. Once this preprocessing step is completed, you can proceed to train and test the network using the data within this `superpixels` folder.

📁 Data Preparation

This repository uses the same UAV-H2 datasets as our previous work (WHU-Hi-HongHu, WHU-Hi-LongKou, WHU-Hi-HanChuan, and QUH-Qingyun).
To prepare the training and testing data, we now adopt a superpixel‑based batch generation strategy.
First, download the raw datasets from the following link and unzip them locally:


###########################################

Link: https://pan.quark.cn/s/311741ab55ad
Extraction Code: PaY1

###########################################


After downloading, replace the corresponding empty dataset folders in this repository with the actual data, e.g.:

The split datasets/WHU-Hi-HongHu/Image32_step_patch/HSI-rad
→ ./oold/WHU-Hi-HongHu/Image32_step_patch/HSI-rad

Similarly, replace the folders under Labels/ as needed.

Second, generate the superpixel batches required by C2F-GESNet by running:

NEW_make_aug_superpixels_batches.py

This script will process each dataset, produce augmented superpixel batches, and save them under the appropriate directory. You can control parameters such as the number of superpixels, augmentation settings, and train/test split ratios directly inside the script. The generated files will be used transparently during training and testing.

⚠️ Note: 

Inside each dataset's Image32_step_patch folder, please make sure the following text files are present:

NEW_seed10_25_train_aug.txt (augmented training set)

NEW_seed10_25_train.txt (original training set)

NEW_seed10_25_test.txt (test set)

Here, 25 indicates that the minimum training ratio is 25%.

🧪 Code Usage

The entire codebase is organised under the oold directory, which contains the original implementation of C2F-GESNet.

Our network (C2F-GESNet) processes superpixel batches in a coarse-to-fine manner, synergising global dynamic representations with local topological structures for UAV-H2 image classification. The architecture does not alter spatial dimensions; it transforms feature channels across multiple scales.

The main C2F-GESNet architecture is implemented under:

./oold/networks/small_batches_mamba.py

and some of its core modules (e.g. dynamic convolution) can be found in the same folder.

🔹 Training

To begin training, open train_superpixels.py.

For experiment reproducibility, we fix the random seed at the beginning of the script (dataset-specific seeds are clearly noted).

Next, scroll to line 242 and configure the experiment:

Select the dataset you wish to use;

Fix the path to save the model weight in the line like : (/pretrainedweights/_bestMiou_);


🔹 Testing

After training, please run Test the test_XiongAn.py to evaluate the model on the test set. Again, ensure that all model parameters and settings are correctly configured before testing.

If you encounter the bugs while using this code, please do not hesitate to contact us.

Licensing
---------

Copyright (c) 2026 Wenqing Zhou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

Contact Information:
--------------------
Our code has been fully validated and is guaranteed to run successfully as expected. If you run into any bugs, have questions about the implementation, or need assistance with the setup, please feel free to contact me directly. I am happy to help!

Wenqing Zhou

Chang'an University (may change to Northwestern Polytechnical University), Xi’an, China

📧 Email: 1641249599@chd.edu.cn 

