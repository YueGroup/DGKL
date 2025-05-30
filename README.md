# DGKL: Deep Graph Kernel Learning for Uncertainty Quantification in Catalysis

[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-Latest-blue.svg)](https://chemrxiv.org/engage/chemrxiv/article-details/67dc2d6381d2151a022b2aad)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**DGKL** (Deep Graph Kernel Learning) is a framework that combines graph neural networks with Gaussian processes to enable accurate uncertainty quantification in catalysis. It provides reliable predictions of adsorption energies with calibrated uncertainty estimates, crucial for computational catalyst screening and discovery.

## 🎯 Key Features

- **Dual-level uncertainty quantification**: Captures both material-level and atomic-level uncertainties
- **State-of-the-art performance**: Outperforms existing uncertainty quantification methods in catalysis
- **Multiple GNN backbones**: Supports SchNet and PaiNN architectures
- **Flexible kernel learning**: Learnable graph kernels for improved uncertainty estimates
- **Comprehensive benchmarking**: Tested on CatHub and OC20 datasets

## 📋 Requirements

### System Requirements
- **OS**: Linux (Ubuntu 20.04+ recommended)
- **GPU**: NVIDIA GPU with CUDA support (tested on A100, V100, RTX 4060)
- **Memory**: 16GB+ RAM recommended
- **Storage**: ~50GB for datasets and models

### Software Dependencies
- Python 3.10+
- PyTorch 2.0+ with CUDA support
- PyTorch Geometric
- GPyTorch 1.11+
- ASE (Atomic Simulation Environment)
- PyTorch Lightning 2.0+
- Weights & Biases (optional, for experiment tracking)

## 🛠️ Installation

### Quick Start with Poetry
```bash
# Clone the repository
git clone https://github.com/yourusername/DGKL.git
cd DGKL

# Install Poetry if not already installed
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install

# Activate the virtual environment
poetry shell
```

### Alternative: Manual Installation
```bash
# Create a virtual environment
python -m venv dgkl_env
source dgkl_env/bin/activate  # On Linux/Mac

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install pytorch-geometric gpytorch ase pytorch-lightning wandb
```

## 📂 Project Structure

```
DGKL/
├── cat_uncertainty/           # Core implementation package
│   ├── data/                 # Data processing and loading utilities
│   │   ├── datamodule.py    # PyTorch Lightning data module
│   │   ├── lmdb_dataset.py  # LMDB dataset handler
│   │   └── soap_transform.py # SOAP descriptor transformations
│   ├── dgkl/                 # DGKL model implementation
│   │   ├── dgkl.py          # Main DGKL model
│   │   ├── kmeans_init.py   # K-means initialization for inducing points
│   │   └── train_*.py       # Training scripts for different models
│   ├── graph_models/         # Graph neural network implementations
│   │   ├── models/          # GNN architectures (SchNet, PaiNN, etc.)
│   │   ├── graph_trainer.py # PyTorch Lightning trainer
│   │   └── optimizers.py    # Custom optimizers
│   ├── ensemble_model/       # Ensemble baseline implementation
│   ├── evidential_model/     # Evidential regression baseline
│   └── monte_carlo_model/    # MC Dropout baseline
├── experiments/              # Experiment scripts and results
│   ├── DGKL/                # DGKL experiments
│   ├── DGKL_Atomic/         # Atomic-level DGKL experiments
│   ├── Ensemble/            # Ensemble baseline experiments
│   ├── Evidential/          # Evidential baseline experiments
│   └── MCD/                 # MC Dropout experiments
└── Paper/                   # Publication materials
```

## 🚀 Quick Start

### 1. Data Preparation
First, download and prepare the datasets:

```python
from cat_uncertainty.data import DataModule

# For CatHub dataset
datamodule = DataModule(
    dataset="cathub",
    batch_size=32,
    num_workers=4
)

# For OC20 dataset
datamodule = DataModule(
    dataset="oc20",
    batch_size=16,
    num_workers=4
)
```

### 2. Training DGKL Model

```python
from cat_uncertainty.dgkl import DGKL
from cat_uncertainty.graph_models import SchNet

# Initialize GNN backbone
gnn = SchNet(
    hidden_channels=128,
    num_filters=128,
    num_interactions=6,
    num_gaussians=50
)

# Initialize DGKL model
model = DGKL(
    gnn_model=gnn,
    num_inducing_points=500,
    kernel_type="rff",  # Random Fourier Features
    dual_level=True     # Enable atomic-level uncertainty
)

# Train the model
trainer = pl.Trainer(
    max_epochs=100,
    gpus=1,
    precision=16
)
trainer.fit(model, datamodule)
```

### 3. Making Predictions with Uncertainty

```python
# Make predictions
predictions, uncertainties = model.predict(test_data)

# For atomic-level predictions
atomic_preds, atomic_uncerts = model.predict_atomic(test_data)
```

## 📊 Reproducing Paper Results

To reproduce the results from our paper, navigate to the `experiments/` directory and run the appropriate scripts:

```bash
# For DGKL experiments on CatHub with SchNet
cd experiments/DGKL/CatHub_SchNet/comp_1/
python script.py

# For ensemble baseline
cd experiments/Ensemble/CatHub_SchNet/comp_1/
python script.py
```

Each experiment directory contains:
- `script.py`: Main training script
- `*.log`: Training logs
- Configuration files for hyperparameters

## 🔬 Methodology

DGKL combines the representational power of graph neural networks with the uncertainty quantification capabilities of Gaussian processes:

1. **Graph Neural Network Backbone**: Extracts meaningful representations from molecular structures
2. **Learnable Graph Kernels**: Captures similarity between molecular graphs for uncertainty estimation
3. **Dual-Level Uncertainty**: Provides both material-level and atomic-level uncertainty estimates
4. **Scalable Implementation**: Uses inducing points and random Fourier features for computational efficiency

## 🤝 Contributing

We welcome contributions! Please feel free to submit issues, fork the repository, and create pull requests.

### Development Setup
```bash
# Clone your fork
git clone https://github.com/yourusername/DGKL.git
cd DGKL

# Install in development mode
poetry install --with dev

# Run tests
poetry run pytest

# Format code
poetry run black cat_uncertainty/
poetry run isort cat_uncertainty/
```

## ⭐ Acknowledgements

This work builds upon several excellent open-source projects:
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [PyTorch Geometric](https://pyg.org/) - Graph neural network library
- [PyTorch Lightning](https://lightning.ai/) - High-level PyTorch wrapper
- [GPyTorch](https://gpytorch.ai/) - Gaussian processes in PyTorch
- [ASE](https://wiki.fysik.dtu.dk/ase/) - Atomic Simulation Environment
- [Open Catalyst Project](https://opencatalystproject.org/) - Datasets and benchmarks

## 📝 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{mamun2025deep,
  title={Deep Graph Kernel Learning for Material and Atomic Level Uncertainty 
         Quantification in Adsorption Energy Prediction},
  author={Mamun, Osman and Yang, Chen and Yue, Shuyi},
  journal={ChemRxiv},
  year={2025},
  doi={10.26434/chemrxiv-2025-pfng2-v2},
  note={Preprint}
}
```

## 📫 Contact

For questions and feedback:
- **Lead Author**: Osman Mamun (mamun.che06@gmail.com)
- **GitHub Issues**: [Create an issue](https://github.com/yourusername/DGKL/issues)
- **Discussions**: [Start a discussion](https://github.com/yourusername/DGKL/discussions)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

