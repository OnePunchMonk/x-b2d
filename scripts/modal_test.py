"""Run the targeted unit tests on Modal CPU (never locally, never the full suite)."""
import pathlib

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("xb2d-test")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6", "scipy==1.15.3", "pytest==8.4.1")
    .add_local_dir(ROOT / "xb2d", remote_path="/root/repo/xb2d")
    .add_local_dir(ROOT / "tests", remote_path="/root/repo/tests")
)


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def run_tests(target: str) -> int:
    import subprocess

    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", target], cwd="/root/repo", capture_output=True, text=True
    )
    print(proc.stdout[-4000:])
    print(proc.stderr[-2000:])
    return proc.returncode


@app.local_entrypoint()
def main(target: str = "tests/test_metrics.py"):
    code = run_tests.remote(target)
    print(f"pytest exit code: {code}")
    raise SystemExit(code)
