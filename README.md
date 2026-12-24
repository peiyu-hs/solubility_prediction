# Aqueous Solubility Prediction with Graph Neural Networks and Atom-Level Transformers

**Status:** notebooks 01–06 complete; reliability analysis (notebook 07) in progress.

Predicting aqueous solubility (logS) from molecular structure on the AqSolDB dataset,
with an evaluation designed to avoid the usual leaks: a label-blind, structure-based
split, results reported separately for mixtures, and every comparison backed by a
paired bootstrap or a multi-seed spread rather than a single run.

The models are built from the ground up in PyTorch (no Chemprop, no torch-geometric):
classical baselines, a message-passing GNN, an atom-level transformer and a hybrid of
the two.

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
| GNN, 5-model ensemble | molecular graph only | 0.936 | 0.822 |
| Transformer, single model (mean of 5 seeds) | molecular graph only | 1.063 ± 0.023 | 0.770 |
| Transformer, 5-model ensemble | molecular graph only | 0.956 | 0.814 |
| Hybrid, single model (mean of 5 seeds) | molecular graph only | 1.015 ± 0.014 | 0.790 |
| Hybrid, 5-model ensemble | molecular graph only | 0.924 | 0.826 |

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
ensemble is +0.019 RMSE (95% CI [-0.014, +0.055]), again indistinguishable. The
transformer is less stable: single models are about 0.09 RMSE worse and about twice as
variable across seeds, and shrinking the model did not help. Notebook 04 documents the
sweep.

**Summing before attending helps single models, not clearly the ensemble.** In
notebook 05, two message-passing layers in front of the transformer give a single-model
RMSE of 1.015 ± 0.014 and a five-model ensemble of 0.924. The paired bootstrap gives
-0.023 (95% CI [-0.059, +0.014]) against the transformer and -0.012 ([-0.047, +0.021])
against the GNN. Both intervals include zero, so no improvement is claimed.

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
information across atoms, so for 1-butanol it gives the hydroxyl oxygen +0.72 where
hiding the atom (occlusion) changes the prediction by +3.17. Occlusion is used instead.

![Alcohol series: dataset versus prediction, and hydroxyl occlusion](results/figures/alcohol_series.png)

On the linear alcohol series the model captures the steady fall in solubility from
butanol to octanol (about -0.57 per CH2 predicted, -0.65 in the data) and a positive,
broadly stable hydroxyl contribution. It also shows a failure below butanol, where the
predicted trend runs the wrong way (methanol is underpredicted by 1.5). Errors for
C4–C8 lie between -0.07 and +0.25 in the latest run; an earlier run sat 0.2–0.5 logS
above the data, so such offsets depend on the training run. Occlusion values describe
the model, not real chemistry.

### Functional-group effects

Notebook 06. Each group is removed from test molecules and the model's change in
predicted logS is compared with the change observed in matched pairs, where the edited
molecule is also in AqSolDB (6,680 pairs). Eight groups are editable: methyl,
methylene, alcohol OH, phenol OH, carboxylic acid, primary amine, chlorine and nitro.
`n` counts removals (up to three per molecule), not molecules. Three ways of removing a
group are compared:

- **atoms one by one**: hide each atom of the group in turn (padding mask) and sum the effects
- **group hidden**: hide all atoms of the group at once (padding mask)
- **group to H**: replace the group by hydrogen and predict the edited molecule

For a one-atom group the first two are identical.

![Predicted effect of each group](results/figures/group_effects_distribution.png)

**Atoms versus the whole group.** Test RMSE of the predicted effect, subset A (the
original molecule is in the test set). Lower is better.

| Group | n | Atoms one by one | Group hidden | Group to H |
|---|---:|---:|---:|---:|
| alcohol OH | 99 | 0.97 | 0.97 | 0.86 |
| carboxylic acid | 123 | 1.23 | 1.12 | 0.80 |
| chlorine | 151 | 0.78 | 0.78 | 0.47 |
| methyl | 545 | 0.81 | 0.81 | 0.58 |
| methylene | 491 | 0.70 | 0.70 | 0.69 |
| nitro | 67 | 1.08 | 1.14 | 0.81 |
| phenol OH | 69 | 0.77 | 0.77 | 0.63 |
| primary amine | 29 | 1.11 | 1.11 | 1.03 |

![RMSE of the three removal methods](results/figures/group_effects_rmse.png)

Replacing the group by hydrogen has the lowest RMSE in every group in subset A. Hiding
the whole group instead of its atoms one by one helps only for the carboxylic acid
(1.23 to 1.12) and is mixed for nitro. In subset B, where the edited molecule is also
absent from the training set, the advantage of group-to-H disappears for alcohol OH,
methylene and primary amine, so it should not be read as a general rule.

![Model against data, typical effect](results/figures/group_effects_real_vs_model.png)

![Effect against molecule size](results/figures/group_effects_by_size.png)

The effect of a group depends on molecule size: removing an alcohol OH changes the
observed logS by about +1.7 for molecules of 7–10 heavy atoms and about +0.55 above
25 heavy atoms, and methyl and methylene effects shrink with size too. The values
describe the model's behaviour; they are not measured group contributions.

### Reliability

- **Ensemble spread** is a population-level confidence band, not a per-molecule error
  bar. Error rises across quintiles of predictive standard deviation (0.70 to 1.37
  RMSE), but the rank correlation with absolute error is only 0.19, and the mean spread
  (0.24) understates the mean absolute error (about 0.64) by a factor near 2.7. It
  needs recalibration before it can be shown as an interval.
- **Error grows with molecule size**: for the transformer ensemble, RMSE is 0.66–0.72
  up to 10 heavy atoms and 1.42 above 40.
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
Hybrid: message passing + transformer         (05)
   ↓
Functional-group effects                      (06)
   ↓
Calibration, applicability domain, ionisation (07, in progress)
```

## Notebooks

| Notebook | Content |
|---|---|
| `01_data_exploration.ipynb` | logS distribution, SMILES validation, multi-fragment records, element coverage, problematic records |
| `02_split_and_baseline.ipynb` | Murcko-scaffold group split with structure-only regrouping, overlap and similarity checks, mean / Ridge / XGBoost baselines |
| `03_gnn.ipynb` | Hand-written message-passing GNN, descriptors ablation, five-seed spread, deep ensemble, uncertainty check; saves the ensemble weights |
| `04_transformer.ipynb` | Graph-biased atom transformer, size sweep, paired bootstrap against the GNN, occlusion attribution, alcohol-series check |
| `05_hybrid_transformer.ipynb` | Two summing message-passing layers in front of the transformer; five seeds, ensemble, paired bootstrap against notebooks 03 and 04 |
| `06_functional_groups.ipynb` | Removal of eight functional groups from test molecules; three removal methods compared against matched pairs in AqSolDB |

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
`01`, `02`, `03`, `04` and `05`. Notebook 06 documents the functional-group analysis and its
saved outputs; it cannot be re-run from the top (see its Limitation section). Notebook 02 writes the frozen split to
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
│   ├── 04_transformer.ipynb
│   ├── 05_hybrid_transformer.ipynb
│   └── 06_functional_groups.ipynb
├── src/
│   ├── evaluate.py
│   └── predict.py
├── data/
│   └── processed/            # frozen split; raw and interim data are not tracked
├── results/
│   ├── figures/
│   └── tables/
├── models/                   # trained weights, not tracked
├── LICENSE
├── DATA_LICENSE.txt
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

- Notebook 07: recalibrate the ensemble spread, define an applicability domain from
  similarity to the training set, and flag ionisable compounds, each with stratified
  error.
- External validation on compounds outside AqSolDB (ChEMBL solubility assays), after
  removing overlap by InChIKey and reporting by applicability-domain bin.
- Wrap the prediction, applicability-domain and attribution functions behind a small
  app.

## Tools

Python · PyTorch · RDKit · XGBoost · scikit-learn · Pandas · NumPy · Matplotlib ·
Therapeutics Data Commons

## Data and references

This project uses the **AqSolDB (Aqueous Solubility Database)** dataset.
**Source:** [AqSolDB: A Curated Aqueous Solubility Dataset](https://www.kaggle.com/datasets/sorkun/aqsoldb-a-curated-aqueous-solubility-dataset)

AqSolDB is distributed under the MIT License (Copyright (c) 2019 Murat Cihan Sorkun);
see `DATA_LICENSE.txt`.

- Sorkun, M. C., Khetan, A., Er, S. **AqSolDB, a curated reference set of aqueous
  solubility and 2D descriptors for a diverse set of compounds.** *Scientific Data* 6,
  143 (2019). doi:10.1038/s41597-019-0151-1
- Huang, K. et al. **Therapeutics Data Commons: Machine Learning Datasets and Tasks for
  Drug Discovery and Development.** NeurIPS 2021 Datasets and Benchmarks.
  arXiv:2102.09548

---
**This repository is under active development. Results and methodology may change as the project evolves.**