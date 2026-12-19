"""Two checks on cached features (Modal CPU, no GPU).

1. Bridge significance: bridge_report over 10 calibration/held-out seeds (concept split),
   paired differences vs no-bridge for Procrustes and CORAL; mean, 95% t-interval, and
   count of seeds with a positive difference.
2. Matched within-session comparison: pooled split-half with 20 reps per concept drawn
   from all sessions (10 templates, 10 tests) vs within-session split-half (10 vs 10).
Writes /results/bridge_matched_sub-01.json."""
import json
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-bridge-matched")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "scipy", "mne")
         .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d"))
data_vol = modal.Volume.from_name("xb2d-data")
results_vol = modal.Volume.from_name("xb2d-results", create_if_missing=True)
SIZES = ["xtiny", "tiny", "small", "base"]
SUBJECT = "sub-01"


def trial_index():
    import numpy as np
    from xb2d.eeg import load_stream, trigger_onsets
    all_codes, all_ses = [], []
    for ses in range(1, 5):
        stream = load_stream(f"/data/eeg/raw-eeg/{SUBJECT}/ses-0{ses}/raw_eeg_test.npy")
        _, codes = trigger_onsets(stream)
        all_codes.append(codes)
        all_ses.append(np.full(len(codes), ses))
    all_codes = np.concatenate(all_codes)
    all_ses = np.concatenate(all_ses)
    uniq, counts = np.unique(all_codes, return_counts=True)
    order = np.argsort(np.abs(counts - np.median(counts)), kind="stable")
    keep = np.sort(uniq[order[:200]])
    m = int(counts[order[:200]].min())
    sel = np.flatnonzero(np.isin(all_codes, keep))
    retained = []
    for c in keep:
        idx = sel[all_codes[sel] == c]
        retained.append(idx[np.argsort(all_ses[idx], kind="stable")][:m])
    retained = np.concatenate(retained)
    return all_codes[retained], all_ses[retained], keep, m, retained


@app.function(image=image, cpu=4, memory=49152, timeout=7200, volumes={"/data": data_vol, "/results": results_vol})
def run() -> dict:
    import numpy as np
    from scipy import stats
    sys.path.insert(0, "/root/repo")
    from xb2d.bridge import bridge_report
    from xb2d.metrics import split_half_identification

    codes, ses, keep, m, retained = trial_index()
    n_cls = len(keep)
    out = {}
    for size in SIZES:
        F = np.load(f"/data/eeg/feats_{SUBJECT}_{size}_continuous.npy").astype(np.float32)
        assert F.shape[0] == len(retained), "cache rows do not match the retained trial index"
        y = codes
        d_proc, d_coral, base_none = [], [], []
        src = np.isin(ses, [1, 2])
        tgt = np.isin(ses, [3, 4])
        for seed in range(10):
            r = bridge_report(F[src], y[src], F[tgt], y[tgt], seed=seed)
            base_none.append(r["no_bridge"])
            d_proc.append(r["procrustes"] - r["no_bridge"])
            d_coral.append(r["coral"] - r["no_bridge"])
        def tci(x):
            x = np.array(x); n = len(x)
            half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
            return {"mean": float(x.mean()), "ci95": [float(x.mean() - half), float(x.mean() + half)],
                    "n_positive": int((x > 0).sum()), "of": n}
        # matched within-session: pooled 20 reps per concept (10v10) vs each session 10v10
        # Matched template count: K reps per concept in both arms, split K/2 templates vs K/2 tests.
        # Pooled arm mixes sessions on both sides (the definition of pooled); within arm does not.
        rng = np.random.default_rng(0)
        grid = F.reshape(n_cls, m, -1)
        ses_grid = ses.reshape(n_cls, m)
        K = min(min(int((ses_grid[c] == s).sum()) for c in range(n_cls)) for s in range(1, 5))
        K -= K % 2  # even, so both halves have K/2 reps
        pooled = []
        for _ in range(10):
            g = np.stack([grid[c, rng.choice(m, K, replace=False)] for c in range(n_cls)])
            pooled.append(split_half_identification(g))
        within = {}
        for s in range(1, 5):
            g = np.stack([grid[c, rng.choice(np.flatnonzero(ses_grid[c] == s), K, replace=False)] for c in range(n_cls)])
            within[str(s)] = {"reps": K, "top1": float(split_half_identification(g))}
        out[size] = {
            "no_bridge_mean": float(np.mean(base_none)),
            "procrustes_minus_none": tci(d_proc),
            "coral_minus_none": tci(d_coral),
            "matched_reps_per_arm": K,
            "pooled_matched": {"mean": float(np.mean(pooled)), "sd_over_splits": float(np.std(pooled))},
            "within_session_matched": within,
            "within_session_mean": float(np.mean([v["top1"] for v in within.values()])),
        }
        print(size, json.dumps(out[size]), flush=True)
        del F, grid
    pathlib.Path("/results/bridge_matched_sub-01.json").write_text(json.dumps(out, indent=2))
    results_vol.commit()
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(run.remote(), indent=2))
