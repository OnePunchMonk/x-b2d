"""Phase 1 + Phase 2 (EEG only) on Modal GPU: universal-brain embeddings of THINGS-EEG2
sub-01 test sessions, Gate 1 identification over 200 concepts, A1 ablation, cross-session
bridges, and checkpoint geometry.

Outputs (results volume): phase12_{size}.json and class_means_{size}.npy per checkpoint.
Encoder features are cached on the data volume before any metric is computed, so a
crash in the metrics step resumes from the cache instead of repeating the GPU pass.

Budget: one A10G, four checkpoints, timeout 3 h cap (expected well under 1 GPU-hour)."""

import json
import pathlib

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-phase12")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("universal-brain", "huggingface_hub==0.36.0", "numpy", "scipy", "mne")
    .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d")
)
data_vol = modal.Volume.from_name("xb2d-data", create_if_missing=True)
results_vol = modal.Volume.from_name("xb2d-results", create_if_missing=True)
REPO = "gasparyanartur/things-eeg2"
SIZES = ["xtiny", "tiny", "small", "base"]
N_CONCEPTS = 200


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=65536,  # base holds ~6 GB per feature copy; 64 GB leaves headroom
    timeout=3 * 3600,
    volumes={"/data": data_vol, "/results": results_vol},
)
def run(sizes: list[str] = SIZES, subject: str = "sub-01") -> dict:
    import inspect
    import sys

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from universal_brain import load_encoder, load_processor

    sys.path.insert(0, "/root/repo")
    from xb2d.bridge import bridge_report
    from xb2d.eeg import load_stream, to_raw, trigger_onsets
    from xb2d.embed import WINDOW_S, onset_features, onset_starts, zero_outside_first_second
    from xb2d.metrics import rsa, linear_cka, split_half_identification

    # 1. download the four test sessions (trusted public HF dataset) into the volume
    sessions = {}
    for ses in range(1, 5):
        path = hf_hub_download(
            REPO, f"raw-eeg/{subject}/ses-0{ses}/raw_eeg_test.npy", repo_type="dataset", local_dir="/data/eeg"
        )
        stream = load_stream(path)
        onsets, codes = trigger_onsets(stream)
        raw, dropped = to_raw(stream)
        fif = f"/data/eeg/{subject}_ses{ses}_test_raw.fif"
        raw.save(fif, overwrite=True, verbose=False)
        sessions[ses] = {"fif": fif, "onsets_s": onsets / stream["sfreq"], "codes": codes, "dropped": dropped}
        del stream, raw
        data_vol.commit()

    report = {"subject": subject, "sessions": {}, "sizes": {}}
    for ses, s in sessions.items():
        uniq, counts = np.unique(s["codes"], return_counts=True)
        report["sessions"][ses] = {
            "n_triggers": int(len(s["codes"])),
            "n_codes": int(len(uniq)),
            "reps_per_code_min_max": [int(counts.min()), int(counts.max())],
            "dropped_channels": s["dropped"],
        }

    # 2. concept selection: the 200 codes whose total count is closest to the median
    #    count. A catch or extra code with an atypical count is dropped; the dropped
    #    codes and their counts are written to the report for inspection.
    all_codes = np.concatenate([s["codes"] for s in sessions.values()])
    all_ses = np.concatenate([np.full(len(s["codes"]), k) for k, s in sessions.items()])
    all_onsets = np.concatenate([s["onsets_s"] for s in sessions.values()])
    uniq, counts = np.unique(all_codes, return_counts=True)
    median = float(np.median(counts))
    order = np.argsort(np.abs(counts - median), kind="stable")
    keep_codes = np.sort(uniq[order[:N_CONCEPTS]])
    dropped_codes = uniq[order[N_CONCEPTS:]]
    dropped_counts = counts[order[N_CONCEPTS:]]
    kept_counts = counts[order[:N_CONCEPTS]]
    report["n_concepts_kept"] = int(len(keep_codes))
    report["count_median_all_codes"] = median
    report["count_range_kept"] = [int(kept_counts.min()), int(kept_counts.max())]
    report["dropped_codes"] = [int(c) for c in dropped_codes]
    report["dropped_code_counts"] = [int(c) for c in dropped_counts]

    # 3. retained trials: the first `modal_count` reps of each kept concept, ordered by
    #    (concept, session). Features, codes, sessions and grids all use this same index.
    modal_count = int(kept_counts.min())
    report["reps_per_concept"] = modal_count
    sel = np.flatnonzero(np.isin(all_codes, keep_codes))
    retained = []
    for c in keep_codes:
        idx = sel[all_codes[sel] == c]
        idx = idx[np.argsort(all_ses[idx], kind="stable")][:modal_count]
        retained.append(idx)
    retained = np.concatenate(retained)  # ordered by concept, then session
    codes = all_codes[retained]
    ses_id = all_ses[retained]
    onsets = all_onsets[retained]
    n_cls = len(keep_codes)
    assert len(retained) == n_cls * modal_count
    assert np.array_equal(codes.reshape(n_cls, modal_count)[:, 0], keep_codes)

    def cache_path(size, variant):
        return f"/data/eeg/feats_{subject}_{size}_{variant}.npy"

    per_size = {}
    for size in sizes:
        variants = ("continuous", "zero_padded") if size == "tiny" else ("continuous",)
        feats = {}
        if all(pathlib.Path(cache_path(size, v)).exists() for v in variants):
            feats = {v: np.load(cache_path(size, v)) for v in variants}  # resume after a crash
            print(size, "features loaded from cache", flush=True)
        else:
            enc = load_encoder(size, device="eeg", progress=False)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required: refusing to run the encoder on CPU")
            dev = torch.device("cuda")
            # universal-brain's wrapper runs each sub-batch on the encoder's own device,
            # so moving the module is what puts the compute on the GPU
            enc = enc.to(dev).eval()
            print(size, "encoder param device:", str(next(enc.parameters()).device), flush=True)
            proc = load_processor(size, device="eeg")
            if size == sizes[0]:
                report["encoder_forward_signature"] = str(inspect.signature(enc.forward))
            print(size, "encoder param device:", str(next(enc.parameters()).device), flush=True)
            # per-variant feature arrays in retained-trial order
            pieces = {v: [] for v in variants}
            for ses in range(1, 5):
                s = sessions[ses]
                in_ses = ses_id == ses  # rows of the retained set from this session
                starts = onset_starts(onsets[in_ses])
                inputs = proc(s["fif"], starts=starts, duration=WINDOW_S)
                x = inputs["x"].float()
                if x.shape[0] != int(in_ses.sum()):
                    raise RuntimeError(f"ses {ses}: {x.shape[0]} windows for {int(in_ses.sum())} triggers")
                by_variant = {"continuous": x}
                if "zero_padded" in variants:
                    by_variant["zero_padded"] = zero_outside_first_second(x)
                for name, xin in by_variant.items():
                    for i in range(0, len(xin), 128):
                        kw = {"x": xin[i : i + 128].to(dev)}
                        if "channel_positions" in inputs:
                            kw["channel_positions"] = inputs["channel_positions"][i : i + 128].to(dev)
                        with torch.no_grad():
                            tok = enc(**kw).float().cpu()
                        pieces[name].append((ses, onset_features(tok.numpy())))
                        del tok, kw
                del x, by_variant, inputs
            # reorder pieces into retained-trial order (session-major within each concept)
            for v in variants:
                parts = {ses: np.concatenate([f for sx, f in pieces[v] if sx == ses]) for ses in range(1, 5)}
                F = np.zeros((len(retained), parts[1].shape[1]), dtype=np.float32)
                for ses in range(1, 5):
                    F[np.flatnonzero(ses_id == ses)] = parts[ses]
                feats[v] = F
                np.save(cache_path(size, v), F)
                del parts, F
            pieces.clear()
            data_vol.commit()  # cached before any metric is computed
            del enc, proc
            torch.cuda.empty_cache()

        res = {"n_trials": int(len(codes)), "feature_dim": int(feats["continuous"].shape[1])}
        grids = {v: feats[v].reshape(n_cls, modal_count, -1) for v in feats}
        res["gate1_split_half_identification"] = {
            v: float(split_half_identification(g)) for v, g in grids.items()
        }
        res["chance"] = 1.0 / n_cls
        F_c = feats["continuous"]
        res["cross_session_bridge"] = bridge_report(
            F_c[np.isin(ses_id, [1, 2])], codes[np.isin(ses_id, [1, 2])],
            F_c[np.isin(ses_id, [3, 4])], codes[np.isin(ses_id, [3, 4])],
        )
        class_means = grids["continuous"].mean(axis=1)
        del grids, F_c, feats
        per_size[size] = {"res": res, "class_means": class_means}
        report["sizes"][size] = res
        print(size, res["gate1_split_half_identification"], flush=True)
        # one file per checkpoint: a later crash never overwrites finished sizes
        pathlib.Path("/results").mkdir(exist_ok=True)
        pathlib.Path(f"/results/phase12_{size}.json").write_text(
            json.dumps({**report, "sizes": {size: res}}, indent=2, default=float)
        )
        np.save(f"/results/class_means_{size}.npy", class_means.astype(np.float32))
        results_vol.commit()
        data_vol.commit()

    names = list(per_size)
    cm = {n: per_size[n]["class_means"] for n in names}
    report["geometry"] = {
        "cka": {f"{a}|{b}": linear_cka(cm[a], cm[b]) for i, a in enumerate(names) for b in names[i + 1 :]},
        "rsa": {f"{a}|{b}": rsa(cm[a], cm[b]) for i, a in enumerate(names) for b in names[i + 1 :]},
    }
    pathlib.Path("/results/phase12.json").write_text(json.dumps(report, indent=2, default=float))
    results_vol.commit()
    return report


@app.local_entrypoint()
def main(sizes: str = "xtiny,tiny,small,base"):
    report = run.remote(sizes=sizes.split(","))
    print(json.dumps(report, indent=2, default=float))
