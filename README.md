# Molecular Aqueous Solubility Prediction with Machine Learning and GNNs

## **Status: Work in Progress**

An ongoing machine-learning project exploring the prediction of **aqueous solubility (logS)** from molecular structure using the AqSolDB dataset.

The project investigates how different molecular representations and modelling approaches perform on solubility prediction, progressing from classical machine-learning baselines toward **Graph Neural Networks (GNNs)**.

## Result

Evaluated on single-component molecules and salts (n = 1,864), using a
label-blind structure-based split. Multi-component mixtures (n = 32) are
reported separately — a mixture of several organics has no single saturation
solubility, so its logS is not a well-defined target for any model.

| Model | Features | Test RMSE | R² |
|---|---|---:|---:|
| Mean predictor | — | 2.286 | 0.000 |
| Ridge | 96 group counts | 1.516 | 0.532 |
| XGBoost | 2,056 incl. Crippen logP, TPSA | 0.924 | 0.826 |
| GNN (single model) | molecular graph only | 0.969 ± 0.011 | 0.808 |
| **GNN (5-model ensemble)** | **molecular graph only** | **0.915** | **0.829** |

**A graph-only ensemble matches engineered features that carry external
knowledge.** Crippen logP and TPSA are themselves models fitted on outside
experimental data, and logP alone reaches R² 0.356 on this split. The GNN
receives none of that and learns from 6,635 training molecules.

**The descriptors add nothing measurable to the GNN.** Single models gain 0.010
RMSE from them; the ensemble loses 0.011. The sign flips, so the effect is
smaller than run-to-run variation (sd 0.011–0.015 across five seeds).

**Most of the gap between the additive and non-linear models is curvature, not
interaction.** Holding features fixed at 96 group counts, depth-1 boosting —
non-linear but strictly additive — recovers two thirds of the gain. A per-group
constant cannot express that the first hydroxyl raises logS far more than the
fifth.

<p align="center">
  <img src="results/figures/error_vs_similarity.png"
       alt="Error versus structural distance"
       width="500">
</p>

The additive model collapses below 0.4 Tanimoto similarity to the training set —
worse than predicting the training mean — while the non-linear model stays near
0.9 RMSE across the whole range. Non-additivity matters most exactly where
generalisation is hardest.

### Coefficient identifiability

A group-contribution model is only interpretable if its coefficients mean what
they appear to mean. The first fit produced a positive coefficient for
`n_heavy` and a negative one of similar magnitude for carbon count, which is
chemically contradictory.

<p align="center">
  <img src="results/figures/feature_collinearity.png"
       alt="Collinear count features"
       width="650">
</p>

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

## Dataset

This project uses the **AqSolDB (Aqueous Solubility Database)** dataset.

**Source:** [AqSolDB: A Curated Aqueous Solubility Dataset](https://www.kaggle.com/datasets/sorkun/aqsoldb-a-curated-aqueous-solubility-dataset)
---
**This repository is under active development. Results and methodology may change as the project evolves.**
