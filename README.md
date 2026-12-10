# Molecular Aqueous Solubility Prediction with Machine Learning and GNNs

**Status:** notebooks 01–04 complete; reliability analysis (notebook 05) in progress.

Predicting aqueous solubility (logS) from molecular structure on the AqSolDB dataset,
with an evaluation designed to avoid the usual leaks: a label-blind, structure-based
split, results reported separately for mixtures, and every comparison backed by a
paired bootstrap or a multi-seed spread rather than a single run.

The models are built from the ground up in PyTorch (no Chemprop, no torch-geometric):
classical baselines, a message-passing GNN, and an atom-level transformer.

## Results

Evaluated on single-component molecules and salts (n = 1,864) from a label-blind
structure-based split. Multi-component mixtures (n = 32) are reported separately: a
mixture of several organics has no single saturation solubility, so its logS is not a
well-defined target for any model.

| Model | Features | Test RMSE | R² |
|---|---|---:|---:|
| Mean predictor (full test set, n = 1,896) | none | 2.286 | 0.000 |
| Ridge | 96 group counts | 1.516 | 0.532 |
| XGBoost | 2,056 incl. Crippen logP, TPSA | 0.924 | 0.826 |
| GNN, single model (mean of 5 seeds) | molecular graph only | 0.976 ± 0.012 | 0.806 |
| **GNN, 5-model ensemble** | molecular graph only | **0.936** | **0.822** |
| Transformer, single model (mean of 5 seeds) | molecular graph only | 1.057 ± 0.031 | 0.772 |
| Transformer, 5-model ensemble | molecular graph only | 0.947 | 0.817 |

Training on Apple MPS is not bit-for-bit reproducible. Across reruns the GNN ensemble
moved between 0.915 and 0.936 RMSE, so differences between models smaller than that
should not be read as real. All numbers above are from one run.

### What the results say

**A graph-only GNN ensemble matches XGBoost.** The paired bootstrap difference is
+0.012 RMSE (95% CI [-0.044, +0.073]), so the two cannot be told apart. Single GNN
runs are slightly worse. XGBoost uses Crippen logP and TPSA, which are themselves
models fitted on outside experimental data (logP alone reaches R² 0.356 on this
split); the GNN receives none of that and learns from 6,635 training molecules.

**The descriptors add nothing measurable to the GNN.** Their effect changes sign
between comparisons and between reruns, and is smaller than run-to-run variation.

**Attention did not beat message passing.** The transformer ensemble minus the GNN
ensemble is +0.011 RMSE (95% CI [-0.027, +0.052]), again indistinguishable. The
transformer is less stable: single models are about 0.08 RMSE worse and about 2.5
times as variable across seeds, and shrinking the model did not help. Notebook 04
documents the sweep.

**Non-additivity matters.** A linear group-contribution model (Ridge, R² 0.53) is far
behind non-linear models on the same kind of information (R² 0.83). A per-group
constant cannot express that the first hydroxyl raises logS far more than the fifth.
Notebook 02 separates curvature within a group's count from interaction between groups.

### Error versus structural distance

![RMSE by Tanimoto similarity to the training set](results/figures/error_vs_similarity.png)

The additive model collapses below 0.4 Tanimoto similarity to the training set, worse
than predicting the training mean, while the non-linear model stays near 0.9 RMSE across
the whole range. Non-additivity matters most exactly where generalisation is hardest.

### Coefficient identifiability

A group-contribution model is only interpretable if its coefficients mean what they
appear to mean. The first fit produced a positive coefficient for `n_heavy` and a
negative one of similar magnitude for carbon count, which is chemically contradictory.
The count features are strongly collinear, so individual coefficients are not
identifiable even when predictions are good.

![Correlation between group-count features](results/figures/feature_collinearity.png)

### Per-atom attribution

The transformer's additive head is not a faithful per-atom attribution: attention mixes
information across atoms, so for 1-butanol it gives the hydroxyl oxygen +1.10 where
hiding the atom (occlusion) changes the prediction by +3.09. Occlusion is used instead.

![Alcohol series: dataset versus prediction, and hydroxyl occlusion](results/figures/alcohol_series.png)

On the linear alcohol series the model captures the steady fall in solubility from
butanol to octanol (about -0.59 per CH2 predicted, -0.65 in the data) and a positive,
broadly stable hydroxyl contribution. It also shows two failures: predictions sit
0.2–0.5 logS above the data for C4–C8, and below propanol the predicted trend runs the
wrong way (methanol is underpredicted by 1.3). Occlusion values describe the model,
not real chemistry.

### Reliability

- **Ensemble spread** is a population-level confidence band, not a per-molecule error
  bar. Error rises across quintiles of predictive standard deviation (0.70 to 1.37
  RMSE), but the rank correlation with absolute error is only 0.19, and the mean spread
  (0.24) understates the mean absolute error (about 0.64) by a factor near 2.7. It
  needs recalibration before it can be shown as an interval.
- **Error grows with molecule size**: for the transformer ensemble, RMSE is 0.66–0.68
  up to 10 heavy atoms and 1.44 above 40.
- **Mixtures** are the dominant failure mode. The GNN reaches an RMSE of roughly 4–5 on
  the 32 mixtures (it varies between runs) against 1.76 for XGBoost, because sum pooling
  scales with atom count and extrapolates, while trees degrade gracefully.

## What the label means

The target is an aggregated logS (mol/L) merged from nine source datasets. The dataset
does not record pH, temperature or solid-state form, so ionisable compounds and
polymorphs carry noise that no structure-based model can remove. Salts and mixtures are
present as multi-fragment records. This project treats the label noise as a floor on
achievable accuracy rather than something a larger model will fix.

## Workflow

```
AqSolDB
   ↓
Data exploration & quality control            (01)
   ↓
Label-blind structure-based split + baselines (02)
   ↓
Message-passing GNN, deep ensemble            (03)
   ↓
Atom-level transformer, occlusion attribution (04)
   ↓
Calibration, applicability domain, ionisation (05, in progress)
```

## Notebooks

| Notebook | Content |
|---|---|
| `01_data_exploration.ipynb` | logS distribution, SMILES validation, multi-fragment records, element coverage, problematic records |
| `02_split_and_baseline.ipynb` | Murcko-scaffold group split with structure-only regrouping, overlap and similarity checks, mean / Ridge / XGBoost baselines |
| `03_gnn.ipynb` | Hand-written message-passing GNN, descriptors ablation, five-seed spread, deep ensemble, uncertainty check; saves the ensemble weights |
| `04_transformer.ipynb` | Graph-biased atom transformer, size sweep, paired bootstrap against the GNN, occlusion attribution, alcohol-series check |

## Reproducing

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

`rdkit` is pinned below version 2026 in `requirements.txt`. The dataset is downloaded
through Therapeutics Data Commons on first run and stored under `data/raw/`, which is
not tracked.

Run the notebooks in order, from the `notebooks/` folder, with Restart and Run All:
`01`, `02`, `03`, `04`. Notebook 02 writes the frozen split to
`data/processed/split_stratified.csv`; notebook 03 writes
`results/tables/gnn_ensemble_test.csv` and the model weights to `models/`
(git-ignored); notebook 04 reads that CSV. On an Apple-silicon laptop (MPS) 03 takes
roughly 10–15 minutes and 04 roughly 25–30 minutes. The code falls back to CPU.

## Repository structure

```
.
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_split_and_baseline.ipynb
│   ├── 03_gnn.ipynb
│   └── 04_transformer.ipynb
├── src/
│   └── evaluate.py
├── data/
│   └── processed/            # frozen split; raw and interim data are not tracked
├── results/
│   ├── figures/
│   └── tables/
├── models/                   # trained weights, not tracked
├── requirements.txt
└── README.md
```

## Why this project?

Aqueous solubility is an important molecular property in drug discovery, but predicting
it from molecular structure is challenging. Solubility depends not only on structure but
also on pH and ionisation state, salt form, solid-state form, temperature and the
experimental protocol. This project explores both the machine-learning problem and the
chemical limits of structure-based prediction.

## Next steps

- Notebook 05: recalibrate the ensemble spread, define an applicability domain from
  similarity to the training set, and flag ionisable compounds, each with stratified
  error.
- External validation on compounds outside AqSolDB (ChEMBL solubility assays), after
  removing overlap by InChIKey and reporting by applicability-domain bin.
- Functional-group contributions by occluding whole groups, with the GNN ensemble as the
  main model and the transformer as a cross-check.
- Wrap the prediction, applicability-domain and attribution functions behind a small
  app.

## Tools

Python · PyTorch · RDKit · XGBoost · scikit-learn · Pandas · NumPy · Matplotlib ·
Therapeutics Data Commons

## Data and references

This project uses the **AqSolDB (Aqueous Solubility Database)** dataset.
**Source:** [AqSolDB: A Curated Aqueous Solubility Dataset](https://www.kaggle.com/datasets/sorkun/aqsoldb-a-curated-aqueous-solubility-dataset)

- Sorkun, M. C., Khetan, A., Er, S. **AqSolDB, a curated reference set of aqueous
  solubility and 2D descriptors for a diverse set of compounds.** *Scientific Data* 6,
  143 (2019). doi:10.1038/s41597-019-0151-1
- Huang, K. et al. **Therapeutics Data Commons: Machine Learning Datasets and Tasks for
  Drug Discovery and Development.** NeurIPS 2021 Datasets and Benchmarks.
  arXiv:2102.09548

---
**This repository is under active development. Results and methodology may change as the project evolves.**
