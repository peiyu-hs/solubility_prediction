# Molecular Aqueous Solubility Prediction with Machine Learning and GNNs

## **Status: Work in Progress**

An ongoing machine-learning project exploring the prediction of **aqueous solubility (logS)** from molecular structure using the AqSolDB dataset.

The project investigates how different molecular representations and modelling approaches perform on solubility prediction, progressing from classical machine-learning baselines toward **Graph Neural Networks (GNNs)**.

## Current Workflow

```text
AqSolDB
   ↓
Data exploration & quality control
   ↓
Structure-aware train/validation/test split
   ↓
Classical ML baselines
   ↓
Graph Neural Network
   ↓
Evaluation & error analysis
```

## Current Progress

### 1. Data Exploration

`01_data_exploration.ipynb`

Exploration and preprocessing of the solubility dataset, including:

- logS distribution
- SMILES parsing and validation
- molecular structure inspection
- multi-fragment molecules
- element composition
- identification of potentially problematic records

### 2. Structure-Aware Splitting & Baselines

`02_split_and_baseline.ipynb`

Development of a molecular structure-aware evaluation framework, including:

- scaffold/group-based splitting
- duplicate and structural-overlap checks
- Morgan fingerprint similarity
- Tanimoto similarity analysis
- mean-prediction baseline
- Ridge regression
- XGBoost

### 3. Graph Neural Network

`03_gnn.ipynb`

Development of a molecular GNN in PyTorch using:

- atom-level features
- molecular graph connectivity
- message passing
- residual connections
- molecular pooling
- neural-network regression for logS prediction

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_split_and_baseline.ipynb
│   └── 03_gnn.ipynb
├── src/
│   └── evaluate.py
├── data/
├── results/
├── requirements.txt
└── README.md
```

## Why This Project?

Aqueous solubility is an important molecular property in drug discovery, but predicting it from molecular structure is challenging.

Solubility can depend not only on molecular structure, but also on experimental conditions such as:

- pH and ionization state
- salt form
- solid-state form
- temperature
- experimental protocol

This project explores both the **machine-learning problem** and the **chemical limitations of structure-based solubility prediction**.

## Tools

Python · PyTorch · RDKit · XGBoost · scikit-learn · Pandas · NumPy · Matplotlib · Therapeutics Data Commons

## Next Steps

Current development includes:

- refining the molecular splitting strategy
- improving GNN architecture and training
- systematic comparison of baseline and GNN performance
- uncertainty and error analysis
- investigating performance as a function of molecular similarity
- improving treatment of salts and chemically ambiguous records

---

**This repository is under active development. Results and methodology may change as the project evolves.**
