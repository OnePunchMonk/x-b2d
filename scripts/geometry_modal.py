"""CPU-only merge: checkpoint geometry (linear CKA, RSA) on the saved class-means files,
plus collecting the per-size JSONs into one results file. Runs on Modal CPU."""
import json
import pathlib

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-geometry")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6", "scipy==1.15.3")
    .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d")
)
results_vol = modal.Volume.from_name("xb2d-results")
SIZES = ["xtiny", "tiny", "small", "base"]


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes={"/results": results_vol})
def merge() -> dict:
    import sys

    import numpy as np

    sys.path.insert(0, "/root/repo")
    from xb2d.metrics import linear_cka, rsa

    cm = {s: np.load(f"/results/class_means_{s}.npy") for s in SIZES}
    sizes = {}
    for s in SIZES:
        sizes.update(json.loads(pathlib.Path(f"/results/phase12_{s}.json").read_text())["sizes"])
    geometry = {"cka": {}, "rsa": {}}
    for i, a in enumerate(SIZES):
        for b in SIZES[i + 1 :]:
            geometry["cka"][f"{a}|{b}"] = linear_cka(cm[a], cm[b])
            geometry["rsa"][f"{a}|{b}"] = rsa(cm[a], cm[b])
    return {"sizes": sizes, "geometry": geometry}


@app.local_entrypoint()
def main():
    out = merge.remote()
    pathlib.Path("docs/results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float)[:3000])
