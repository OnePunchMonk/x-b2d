"""Per-channel EEG amplitude after image onset, for a scalp map (Modal CPU, no GPU).

For each channel: RMS of the 0-1 s post-onset signal, averaged over all test triggers in
session 1, minus the RMS of the 0.5 s pre-onset baseline. Sensor 2D positions come from the
montage stored in the fif file. Output: /results/topomap_sub-01.json."""

import json
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-topomap")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "mne")
    .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d")
)
data_vol = modal.Volume.from_name("xb2d-data")
results_vol = modal.Volume.from_name("xb2d-results", create_if_missing=True)


@app.function(image=image, cpu=2, memory=16384, timeout=1800,
              volumes={"/data": data_vol, "/results": results_vol})
def run() -> dict:
    import mne
    import numpy as np

    sys.path.insert(0, "/root/repo")
    from xb2d.eeg import load_stream, trigger_onsets

    mne.set_log_level("ERROR")
    stream = load_stream("/data/eeg/raw-eeg/sub-01/ses-01/raw_eeg_test.npy")
    onsets, _ = trigger_onsets(stream)
    onsets_s = onsets / stream["sfreq"]  # sample indices -> seconds
    raw = mne.io.read_raw_fif("/data/eeg/sub-01_ses1_test_raw.fif", preload=True, verbose=False)
    raw.filter(0.5, 40.0, verbose=False)
    sfreq = raw.info["sfreq"]
    # The fif holds stream values x 1e-6 (xb2d/eeg.py UNIT_SCALE). The stream is already in
    # volts, so microvolts = fif value x 1e12.
    data = raw.get_data() * 1e12
    names = raw.ch_names
    # 2D scalp projection: top-down x/y from the montage's head-frame positions
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(names))])
    xy = pos[:, :2]
    r = np.linalg.norm(xy, axis=1).max()
    if r == 0:
        raise RuntimeError("no sensor positions in the fif file")
    xy = xy / r  # scaled to the unit disc (top-down x/y, not an azimuthal projection)
    post = []
    pre = []
    for t in onsets_s:
        a, b = int(t * sfreq), int((t + 1.0) * sfreq)
        c, d = int((t - 0.5) * sfreq), int(t * sfreq)
        if c < 0 or b > data.shape[1]:
            continue
        post.append(np.sqrt((data[:, a:b] ** 2).mean(axis=1)))
        pre.append(np.sqrt((data[:, c:d] ** 2).mean(axis=1)))
    if not post:
        raise RuntimeError("no trigger has a full window inside the recording")
    delta = np.mean(post, axis=0) - np.mean(pre, axis=0)
    out = {
        "subject": "sub-01",
        "session": 1,
        "n_triggers": len(post),
        "channels": [
            {"name": n, "x": float(xy[i, 0]), "y": float(xy[i, 1]), "rms_delta_uV": float(delta[i])}
            for i, n in enumerate(names)
        ],
    }
    pathlib.Path("/results").mkdir(exist_ok=True)
    pathlib.Path("/results/topomap_sub-01.json").write_text(json.dumps(out, indent=2))
    results_vol.commit()
    return out


@app.local_entrypoint()
def main():
    out = run.remote()
    print(json.dumps({"n_triggers": out["n_triggers"], "n_channels": len(out["channels"])}))
    vals = sorted(out["channels"], key=lambda c: -c["rms_delta_uV"])
    print("top:", [(c["name"], round(c["rms_delta_uV"], 2)) for c in vals[:5]])
