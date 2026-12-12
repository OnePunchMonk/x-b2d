"""Read-only probe: download ONE THINGS-EEG2 test .npy (sub-01, ses-01) on Modal CPU
and print the structure of the pickled object. No GPU, no training, no writes."""
import modal

app = modal.App("xb2d-inspect")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0", "numpy")


@app.function(image=image, cpu=2, memory=8192, timeout=1200)
def inspect() -> str:
    import pickle
    import numpy as np
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="gasparyanartur/things-eeg2",
        repo_type="dataset",
        filename="raw-eeg/sub-01/ses-01/raw_eeg_test.npy",
        local_dir="/root/data",
    )
    # Accepted risk: allow_pickle unpickles third-party code. The container has no
    # secrets, no volumes and no network use beyond this one download, and it is
    # discarded after the call. Do not reuse this pattern outside a sandbox.
    obj = np.load(path, allow_pickle=True)
    lines = [f"type={type(obj)} dtype={obj.dtype} shape={obj.shape}"]
    if obj.dtype == object and obj.shape == ():
        item = obj.item()
        lines.append(f"item type={type(item)}")
        if isinstance(item, dict):
            for k, v in item.items():
                lines.append(f"  key={k!r} type={type(v)} shape={getattr(v, 'shape', None)} dtype={getattr(v, 'dtype', None)}")
            names = list(item["ch_names"])
            lines.append(f"sfreq={item['sfreq']} n_ch={len(names)} duration_s={item['raw_eeg_data'].shape[1] / item['sfreq']:.1f}")
            lines.append(f"ch_names={names}")
            data = item["raw_eeg_data"]
            for i, name in enumerate(names):
                if any(t in str(name).lower() for t in ("trig", "stim", "sti", "event", "status")):
                    vals, counts = np.unique(data[i], return_counts=True)
                    lines.append(f"trigger candidate {name!r}: {len(vals)} unique values, n_nonzero={int((data[i] != 0).sum())}, first_vals={vals[:12].tolist()}")
    return "\n".join(lines)


@app.local_entrypoint()
def main():
    print(inspect.remote())
