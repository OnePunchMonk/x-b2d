"""Significance of Gate 1 identification on cached features (Modal CPU, no GPU).

Fixed 10 random split-halves per encoder. Per split, z-scored template correlations are
computed once; per-trial predictions are then reused for every test.
  - observed: mean top-1 over the 10 fixed splits.
  - permutation null: trial labels shuffled independently inside each split, averaged over
    the same 10 splits, 1000 replicates; one-sided p = P(null >= observed).
  - concept bootstrap: resample concepts, average per-concept accuracy over the same 10 splits.
Writes /results/signif_sub-01.json."""
import json
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-signif")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy")
data_vol = modal.Volume.from_name("xb2d-data")
results_vol = modal.Volume.from_name("xb2d-results", create_if_missing=True)
SIZES = ["xtiny", "tiny", "small", "base"]


@app.function(image=image, cpu=4, memory=49152, timeout=3600, volumes={"/data": data_vol, "/results": results_vol})
def run() -> dict:
    import numpy as np
    n_cls, reps, n_split, n_perm, n_boot = 200, 80, 10, 1000, 1000
    half = reps // 2
    out = {}
    for size in SIZES:
        F = np.load(f"/data/eeg/feats_sub-01_{size}_continuous.npy").astype(np.float32)
        grid = F.reshape(n_cls, reps, -1)
        rng = np.random.default_rng(0)
        y_trial = np.repeat(np.arange(n_cls), half)  # class label of each test trial
        preds, concept_acc = [], []
        for s in range(n_split):
            p = rng.permutation(reps)
            a, b = p[:half], p[half:2 * half]
            T = grid[:, a].mean(axis=1)
            T = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-12)
            X = grid[:, b].reshape(n_cls * half, -1)
            X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
            C = X @ T.T  # (trials, classes) correlation scores
            pred = C.argmax(1)
            preds.append(pred)
            concept_acc.append(np.array([np.mean(pred[y_trial == c] == c) for c in range(n_cls)]))
        preds = np.stack(preds)  # (splits, trials)
        obs_split = (preds == y_trial[None, :]).mean(axis=1)
        obs = float(obs_split.mean())
        # permutation: shuffle trial labels independently in each split; same 10 splits averaged
        null = np.empty(n_perm)
        for r in range(n_perm):
            null[r] = np.mean([(preds[s] == rng.permutation(y_trial)).mean() for s in range(n_split)])
        p_val = float((np.sum(null >= obs) + 1) / (n_perm + 1))
        # concept bootstrap over the same 10 splits
        CA = np.stack(concept_acc)  # (splits, concepts)
        boots = np.array([CA[:, rng.integers(0, n_cls, n_cls)].mean() for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[size] = {"observed_mean": obs, "per_split": obs_split.tolist(), "ci95": [float(lo), float(hi)],
                     "perm_p_one_sided": p_val, "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95))}
        print(size, json.dumps(out[size]), flush=True)
        del F, grid
    pathlib.Path("/results/signif_sub-01.json").write_text(json.dumps(out, indent=2))
    results_vol.commit()
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(run.remote(), indent=2))
