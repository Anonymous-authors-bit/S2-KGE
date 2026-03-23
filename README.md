# S2-KGE: Core Implementation

> **Note:** This repository contains a **partial release of the core source code** for the anonymous submission introducing the **S2-KGE** (Knowledge Graph Embedding) framework. 

This repository is strictly intended for the double-blind peer-review process. To comply with anonymity guidelines and focus on the primary methodological contributions, we have isolated and uploaded the core model architectures, training pipelines, and essential execution scripts. Full baseline implementations, comprehensive data preprocessing pipelines, and exhaustive experimental logs will be made publicly available upon the paper's acceptance.

## 📁 Repository Structure

The project is built upon PyTorch and [PyTorch Lightning](https://www.pytorchlightning.ai/) to ensure highly modular, reproducible, and scalable research code.

* **`models/`**: Contains the core neural network architectures and mathematical formulations of the S2-KGE model. This is where the primary scoring functions and entity/relation embedding logic reside.
* **`lit_models/`**: PyTorch Lightning modules that encapsulate the training loop. This directory handles the forward pass coordination, loss function computation, optimization steps, and evaluation metrics during validation/testing.
* **`data/` & `dataset/`**: Core data structures and PyTorch `DataLoader` implementations. These modules handle the parsing of Knowledge Graph triples, negative sampling strategies, and batch generation. *(Note: Raw dataset files are not included in this partial release).*
* **`scripts/`**: Executable shell scripts (`.sh`) containing the specific hyperparameter configurations used for different datasets.
* **`main.py`**: The primary entry point of the project. It uses `argparse` to dynamically load specific models, datasets, and training arguments.
* **`requirements.txt`**: A list of Python dependencies required to run the framework.

## 🛠️ Environment Setup

The code is predominantly written in Python, with critical graph operations optimized using Cython. We recommend using `conda` to manage your virtual environment.

**1. Clone the repository:**
```bash
git clone [https://github.com/Anonymous-authors-bit/S2-KGE.git](https://github.com/Anonymous-authors-bit/S2-KGE.git)
cd S2-KGE
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

*Important Note: This repository contains Cython (`.pyx`) files for optimized data processing. Please ensure you have a standard C++ compiler (e.g., `gcc`) installed on your system. The setup process or runtime may automatically compile these files; if not, you may need to run the respective `setup.py` (if applicable) to build the C extensions.*

## 🚀 Usage

Because this is a core code release, you will need to provide your own standard Knowledge Graph dataset files (e.g., `train.txt`, `valid.txt`, `test.txt`) formatted as tab-separated triples `(head, relation, tail)` and place them in the appropriate `data/` directory before running.

### Running via Scripts

The easiest way to execute the code is by using the provided shell scripts, which contain the pre-configured hyperparameters for the core model:

```bash
# Grant execution permissions to the script
chmod +x scripts/run_s2kge.sh

# Execute the training and evaluation pipeline
./scripts/run_s2kge.sh
```

### Running Manually

You can also run the framework directly through the main entry point, overriding parameters as needed (refer to the arguments parsed in `main.py` for a full list of available options):

```bash
python main.py \
    --model_name S2_KGE \
    --dataset FB15k-237 \
    --batch_size 1024 \
    --learning_rate 0.001 \
    --max_epochs 500 \
    --embedding_dim 512 \
    --gpus 1
```

## 📜 License & Anonymity

This code is provided exclusively for the peer-review process. All identifying information has been removed. A formal open-source license will be applied once the review period concludes.
