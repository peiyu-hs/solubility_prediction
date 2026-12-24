"""Predict aqueous solubility (logS, log10 mol/L) from SMILES with the saved
5-model atom-level transformer ensemble from notebook 04.

Command line (from the project root):
    python src/predict.py CCCCO CCO "Oc1ccccc1"
    python src/predict.py --smiles-file molecules.txt      # one SMILES per line

From Python:
    from src.predict import load_ensemble, predict_smiles
    ens = load_ensemble()
    predict_smiles(["CCCCO", "CCO"], ens)

Only unpickle files you trust: loading a pickle can run arbitrary code.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "transformer_ensemble.pkl"


# ---------------------------------------------------------------- featurisation
def one_hot(value, choices):
    """Last slot is an 'other' bucket, so unseen values are still encoded."""
    vec = [0.0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else -1] = 1.0
    return vec


def atom_features(atom, elements):
    return (
        one_hot(atom.GetSymbol(), elements)
        + one_hot(atom.GetDegree(), [0, 1, 2, 3, 4])
        + one_hot(atom.GetFormalCharge(), [-1, 0, 1])
        + one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def featurise(mol, elements, max_dist):
    """One molecule -> (atom features, bond-path distance buckets)."""
    x = torch.tensor([atom_features(a, elements) for a in mol.GetAtoms()],
                     dtype=torch.float32)
    d = Chem.GetDistanceMatrix(mol)
    d = np.where(d > 1e6, max_dist + 1, np.minimum(d, max_dist)).astype(int)
    return x, torch.tensor(d, dtype=torch.long)


def collate(items):
    """Pad every molecule to the longest one in the batch."""
    n_max = max(x.size(0) for x, _ in items)
    X = torch.zeros(len(items), n_max, items[0][0].size(1))
    D = torch.zeros(len(items), n_max, n_max, dtype=torch.long)
    pad = torch.ones(len(items), n_max, dtype=torch.bool)      # True = fake atom
    for i, (x, d) in enumerate(items):
        n = x.size(0)
        X[i, :n] = x
        D[i, :n, :n] = d
        pad[i, :n] = False
    return X, D, pad


# ---------------------------------------------------------------------- model
class AtomTransformerLayer(nn.Module):
    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )

    def forward(self, h, attn_bias):
        z = self.norm1(h)
        out, weights = self.attn(z, z, z, attn_mask=attn_bias,
                                 need_weights=True, average_attn_weights=False)
        h = h + out
        h = h + self.ffn(self.norm2(h))
        return h, weights


class AtomTransformer(nn.Module):
    def __init__(self, n_atom_features, max_dist, dim, n_heads, n_layers, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.embed = nn.Linear(n_atom_features, dim)
        self.dist_bias = nn.Embedding(max_dist + 2, n_heads)
        self.layers = nn.ModuleList(
            AtomTransformerLayer(dim, n_heads, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.contrib = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.intercept = nn.Parameter(torch.zeros(1))

    def forward(self, X, D, pad):
        B, N, _ = X.shape
        h = self.embed(X)
        bias = self.dist_bias(D).permute(0, 3, 1, 2)
        bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
        bias = bias.reshape(B * self.n_heads, N, N)
        for layer in self.layers:
            h, _ = layer(h, bias)
        per_atom = self.contrib(self.norm(h)).squeeze(-1)
        per_atom = per_atom.masked_fill(pad, 0.0)
        return self.intercept + per_atom.sum(dim=1)


# ------------------------------------------------------------------- loading
def load_ensemble(path=DEFAULT_MODEL):
    """Read the .pkl written from notebook 04 and rebuild the five models (CPU)."""
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    cfg = bundle["config"]
    models = []
    for w in bundle["weights"]:
        model = AtomTransformer(cfg["n_atom_features"], cfg["max_dist"], cfg["dim"],
                                cfg["n_heads"], cfg["n_layers"], cfg["dropout"])
        model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v))
                               for k, v in w.items()})
        model.eval()
        models.append(model)
    return {"models": models, "config": cfg,
            "y_mean": bundle["y_mean"], "y_std": bundle["y_std"]}


# ----------------------------------------------------------------- prediction
@torch.no_grad()
def predict_smiles(smiles_list, ensemble, batch_size=128):
    """logS (mol/L, log10) for each SMILES, with the spread of the 5 models.

    `logS_sd` is the standard deviation across the five models. In notebook 04's
    analysis it underestimates the real error by roughly a factor of 2.5, so read
    it as a ranking signal (larger = less trustworthy), not as an error bar.
    """
    cfg = ensemble["config"]
    elements, max_dist = cfg["elements"], cfg["max_dist"]

    rows, items, valid_idx = [], [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            rows.append({"smiles": smi, "logS_pred": np.nan, "logS_sd": np.nan,
                         "n_heavy_atoms": np.nan, "n_fragments": np.nan,
                         "warning": "could not parse SMILES"})
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        n_frag = len(Chem.GetMolFrags(mol))
        notes = []
        if n_frag > 3:
            notes.append("mixture (more than 3 fragments): the model is unreliable here")
        if n_heavy > 40:
            notes.append("more than 40 heavy atoms: test RMSE was about 1.4 for such molecules")
        unseen = sorted({a.GetSymbol() for a in mol.GetAtoms()} - set(elements))
        if unseen:
            notes.append("element(s) not seen in training: " + ", ".join(unseen))
        rows.append({"smiles": smi, "logS_pred": np.nan, "logS_sd": np.nan,
                     "n_heavy_atoms": n_heavy, "n_fragments": n_frag,
                     "warning": "; ".join(notes)})
        items.append(featurise(mol, elements, max_dist))
        valid_idx.append(i)

    if items:
        per_model = []
        for model in ensemble["models"]:
            out = []
            for start in range(0, len(items), batch_size):
                X, D, pad = collate(items[start:start + batch_size])
                out.append(model(X, D, pad))
            per_model.append(torch.cat(out).numpy() * ensemble["y_std"] + ensemble["y_mean"])
        per_model = np.vstack(per_model)
        mean, sd = per_model.mean(0), per_model.std(0)
        for k, i in enumerate(valid_idx):
            rows[i]["logS_pred"] = float(mean[k])
            rows[i]["logS_sd"] = float(sd[k])

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Predict logS from SMILES.")
    parser.add_argument("smiles", nargs="*", help="one or more SMILES strings")
    parser.add_argument("--smiles-file", help="text file with one SMILES per line")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="path to the .pkl")
    args = parser.parse_args()

    smiles = list(args.smiles)
    if args.smiles_file:
        smiles += [ln.strip() for ln in Path(args.smiles_file).read_text().splitlines()
                   if ln.strip()]
    if not smiles:
        parser.error("give at least one SMILES, or --smiles-file")

    result = predict_smiles(smiles, load_ensemble(args.model))
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()