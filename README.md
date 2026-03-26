# SP-DiT: Spectral-Physics Guided Conditional Diffusion with Temporal-attention for Trajectory Prediction

> **🚧 Status: Under Review**
> This repository contains the official PyTorch implementation of the paper *"SP-DiT: Spectral-Physics Guided Conditional Diffusion with Temporal-attention for Trajectory Prediction"*. 
> **Full source code and pre-trained weights will be released immediately after the paper is accepted.** Stay tuned!

## ⚙️ Installation

*(Instructions will be fully applicable once the code is released)*

1. Clone the repository:
```bash
git clone https://github.com/YourUsername/SP-DiT.git 
cd SP-DiT
```

2. Create a conda environment and install dependencies:
```bash
conda create -n spdit python=3.7
conda activate spdit
```
# Install core requirements
```bash
pip install -r requirements.txt
```
# Install PyTorch with CUDA 11.1 support 
```bash
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html 
```

## 📂 Data Preparation
We use the TrajAir and Tartanaviation datasets for training and evaluation. The raw .txt files must be preprocessed using sliding window slicing and Z-Score normalization.

1. Place the raw TrajAir data in ./data/trajair/7days4/processed_data/.
2. Run the preprocessing script:
```bash
python preprocess.py
```

## 🚀 Training
SP-DiT utilizes Distributed Data Parallel (DDP) for efficient training. The training hyperparameters are easily configurable in `config.json`.
To train the model from scratch, run the following command:
```bash
python -m torch.distributed.launch --nproc_per_node=8 --use_env train.py --config config.json
```

## 🧪 Evaluation
To evaluate a trained model using DDIM step-skip acceleration and dual physics-informed guidance sampling:

1. Open `config.json` and set "is_training": false.
2. Update the "model_path" in `config.json` to point to your saved checkpoint.
3. Run the evaluation script:
```bash
python -m torch.distributed.launch --nproc_per_node=8 --use_env test.py --config config.json
```