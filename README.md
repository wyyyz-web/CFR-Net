# CFR-Net: A Coarse-to-Fine Concatenated Dual Decoder Based on Frequency-Space-Structure Fusion

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework](https://img.shields.io/badge/PyTorch-1.10%2B-orange)](https://pytorch.org/)

This repository contains the official implementation of the paper:
**"# CFR-Net: A Coarse-to-Fine Concatenated Dual Decoder Based on Frequency-Space-Structure Fusion for robust remote sensing change detection"**.

<p align="center">
  <img src="samples/vis_gz.png" width="32%" title="GZ-CD Results"/>
  <img src="samples/vis_levir.png" width="32%" title="LEVIR-CD Results"/>
  <img src="samples/vis_sysu.png" width="32%" title="SYSU-CD Results"/>
</p>
<p align="center">
  <em>Visual comparisons on GZ-CD (Left), LEVIR-CD (Middle), and SYSU-CD (Right). Our CFR-Net demonstrates superior robustness and boundary precision.</em>
</p>

## 📖 Abstract

Current state-of-the-art change detection methods face a critical dilemma: achieving robustness against non-stationary pseudo-changes (e.g., seasonal shifts and vegetation phenology) while preserving fine-grained boundary details. Existing lightweight approaches usually sacrifice one aspect for the other. 

To address this challenge, we propose a novel **Coarse-to-Fine Refinement Network (CFR-Net)**. 
1. **Encoder**: CFR-Net employs a Frequency-Spatial-Structural Fusion (FSSF) encoder with a **Dual-Time Mamba** block to effectively filter out interference caused by non-stationary changes.
2. **Decoder**: We introduce a **Cascaded Dual-Decoder** architecture that follows a progressive refinement strategy, gradually refining boundaries using low-level features to generate an accurate change detection mask.

Extensive experiments on **LEVIR-CD**, **GZ-CD**, and **SYSU-CD** datasets demonstrate that CFR-Net consistently outperforms state-of-the-art methods.

## 🚀 Architecture

![Architecture](samples/architecture.png)
*(Figure 2: The overall architecture of the proposed CFR-Net, consisting of the FSSF encoder and Cascaded Dual-Decoder.)*
## 📦 Requirements

* Linux
* Python 3.8+
* PyTorch 1.10+
* CUDA 11.0+

### Installation

```bash
git clone https://github.com/wyyyz-web/CFR-Net.git
cd CFR-Net
pip install -r requirements.txt
```
Note on Mamba: Since our model utilizes Mamba-based blocks, please ensure you have installed causal-conv1d and mamba-ssm correctly according to your CUDA version.

## 📂 Dataset Preparation
We use three public datasets. Please organize your data as follows:
```bash
data/
├── LEVIR-CD/
│   ├── train/
│   ├── val/
│   └── test/
├── GZ-CD/
│   ├── train/
│   ├── val/
│   └── test/
└── SYSU-CD/
    ├── train/
    ├── val/
    └── test/
```
## 🛠️ Training
You can train the model using the following commands. We use MobileNetV2 as the default backbone.

Train on LEVIR-CD:
```bash
python train.py --dataset LEVIR-CD --data_dir ./data/LEVIR-CD --batch_size 8 --epochs 50 --lr 0.0002
```
Train on SYSU-CD:
```bash
python train.py --dataset SYSU-CD --data_dir ./data/SYSU-CD --batch_size 8 --epochs 50
```
## ⚡ Inference
To evaluate the pre-trained model on test sets:
```bash
python predict.py --input_dir ./data/LEVIR-CD/test --weight_path ./weights/cfrnet_levir.pth --output_dir ./results
```
## ⬇️ Pre-trained Models

We provide pre-trained weights for reproduction.

| Dataset | Backbone | F1-Score | Download |
| :--- | :--- | :--- | :--- |
| **LEVIR-CD** | MobileNetV2 | 97.46% | [Link Coming Soon] |
| **GZ-CD** | MobileNetV2 | 94.26% | [Link Coming Soon] |
| **SYSU-CD** | MobileNetV2 | 92.28% | [Link Coming Soon] |
## 📊 Results

Quantitative comparison with SOTA methods (F1-Score):

| Method | LEVIR-CD | GZ-CD | SYSU-CD | FLOPs (G) |
| :--- | :---: | :---: | :---: | :---: |
| FTA-Net | 89.84 | 96.14 | 84.58 | 9.10 |
| GSSR-Net | 92.37 | 93.65 | 86.86 | 33.25 |
| CACD2Net | 92.55 | 92.05 | 87.03 | 210.40 |
| **CFR-Net (Ours)** | **97.46** | **94.26** | **92.28** | **6.54** |
## 🔗 Citation
If you find this work useful for your research, please cite our paper:
```bibtex
@article{cfrnet2026,
  title   = {CFR-Net: A Coarse-to-Fine Concatenated Dual Decoder Based on Frequency-Space-Structure Fusion for Robust Remote Sensing Change Detection},
  author  = {Wang, Yuanzhu and Zhang, Yukun and Xia, Min},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  note    = {Submitted},
  year    = {2026}
}
```
📄 License
This project is released under the MIT License.