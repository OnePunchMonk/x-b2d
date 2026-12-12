"""Controls for Gate 1 on Modal CPU, using the cached encoder features.

Rebuilds the same trial index as scripts/run_phase12_modal.py (same concept selection,
same retained trials, same session labels), checks it against the cached feature rows,
then computes:
  - pooled split-half identification (should reproduce the Gate 1 numbers),
  - within-session split-half identification (each session alone, no pooling),
  - shuffled-label identification (test-half concept labels permuted; should be ~chance).

Outputs /results/controls_sub-01.json on the results volume and prints a summary.
Reads only cached features and the downloaded EEG files; no GPU."""

import json
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-controls")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy", "mne")
    .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d")
)
data_vol = modal.Volume.from_name("xb2d-data")
results_vol = modal.Volume.from_name("xb2d-results", create_if_missing=True)
SIZES = ["xtiny", "tiny", "small", "base"]
N_CONCEPTS = 200
SUBJECT = "sub-01"


@app.function(
    image=image,
    cpu=4,
    memory=49152,
    timeout=2 * 3600,
    volumes={"/data": data_vol, "/results": results_vol},
)
def run() -> dict:
    import numpy as np

    sys.path.insert(0, "/root/repo")
    from xb2d.eeg import load_stream, trigger_onsets
    from xb2d.metrics import identification_accuracy, split_half_identification

    # 1. rebuild the trial index exactly as the main job does
    all_codes, all_ses = [], []
    for ses in range(1, 5):
        path = f"/data/eeg/raw-eeg/{SUBJECT}/ses-0{ses}/raw_eeg_test.npy"
        stream = load_stream(path)
        _, codes = trigger_onsets(stream)
        all_codes.append(codes)
        all_ses.append(np.full(len(codes), ses))
    all_codes = np.concatenate(all_codes)
    all_ses = np.concatenate(all_ses)
    uniq, counts = np.unique(all_codes, return_counts=True)
    median = float(np.median(counts))
    order = np.argsort(np.abs(counts - median), kind="stable")
    keep = np.sort(uniq[order[:N_CONCEPTS]])
    modal_count = int(counts[order[:N_CONCEPTS]].min())
    sel = np.flatnonzero(np.isin(all_codes, keep))
    retained = []
    for c in keep:
        idx = sel[all_codes[sel] == c]
        idx = idx[np.argsort(all_ses[idx], kind="stable")][:modal_count]
        retained.append(idx)
    retained = np.concatenate(retained)
    codes = all_codes[retained]
    ses_id = all_ses[retained]
    n_cls = len(keep)
    assert len(retained) == n_cls * modal_count
    assert np.array_equal(codes.reshape(n_cls, modal_count)[:, 0], keep)

    out = {"subject": SUBJECT, "n_concepts": n_cls, "reps_per_concept": modal_count,
           "chance": 1.0 / n_cls, "sizes": {}}
    for size in SIZES:
        cache = f"/data/eeg/feats_{SUBJECT}_{size}_continuous.npy"
        F = np.load(cache)
        if F.shape[0] != len(retained):
            raise RuntimeError(f"{size}: cache has {F.shape[0]} rows, index has {len(retained)}")
        res = {}
        # pooled split-half: reproduces the Gate 1 number
        grid = F.reshape(n_cls, modal_count, -1)
        res["pooled_split_half"] = split_half_identification(grid)

        # within-session: each session alone, truncated to the smallest per-concept count
        per_ses = {}
        for ses in range(1, 5):
            rows = []
            for c in range(n_cls):
                r = np.flatnonzero(ses_id.reshape(n_cls, modal_count)[c] == ses)
                rows.append(r)
            m = min(len(r) for r in rows)
            g = np.stack([F.reshape(n_cls, modal_count, -1)[c, rows[c][:m]] for c in range(n_cls)])
            per_ses[str(ses)] = {"reps": int(m), "top1": float(split_half_identification(g))}
        res["within_session"] = per_ses
        res["within_session_mean"] = float(np.mean([v["top1"] for v in per_ses.values()]))

        # shuffled labels: templates from half A with true labels; test half B's concept
        # labels permuted, so the true template is no longer paired with its trials
        rng = np.random.default_rng(0)
        half = modal_count // 2
        accs = []
        for _ in range(10):
            perm = rng.permutation(modal_count)
            a, b = perm[:half], perm[half:2 * half]
            templ = grid[:, a].mean(axis=1)
            shuffled_cls = rng.permutation(n_cls)
            test = grid[shuffled_cls][:, b]
            accs.append(identification_accuracy(templ, test))
        res["shuffled_labels"] = float(np.mean(accs))
        out["sizes"][size] = res
        print(size, json.dumps(res), flush=True)
        del F, grid

    pathlib.Path("/results").mkdir(exist_ok=True)
    pathlib.Path(f"/results/controls_{SUBJECT}.json").write_text(json.dumps(out, indent=2))
    results_vol.commit()
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(run.remote(), indent=2))
