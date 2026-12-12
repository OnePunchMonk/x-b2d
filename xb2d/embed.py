"""Universal-brain EEG embeddings for stimulus-locked 8 s windows (ablation A1).

A window is 8 s long and the trigger sits at 4 s, so the 16 patch tokens of 0.5 s
each are: index 8 = [0, 0.5) s after onset, index 9 = [0.5, 1.0) s. Token layout is
assumed channel-major (channel c, patch p -> c*16 + p); the assumption is checked by
shape in the job and stated in the results.
"""

from __future__ import annotations

import numpy as np

WINDOW_S = 8.0
CENTER_S = 4.0
ONSET_PATCHES = (8, 9)
N_PATCHES = 16


def onset_starts(onsets_sec: np.ndarray) -> list[float]:
    return [float(t - CENTER_S) for t in onsets_sec]


def zero_outside_first_second(x):
    """Ablation A1(b): keep only [onset, onset + 1 s) inside the 8 s buffer."""
    n = x.shape[-1]
    per_s = n / WINDOW_S
    keep = slice(int(CENTER_S * per_s), int((CENTER_S + 1.0) * per_s))
    import torch

    out = x.clone()
    mask = torch.ones(n, dtype=torch.bool, device=x.device)
    mask[keep] = False
    out[..., mask] = 0
    return out


def onset_features(tokens) -> np.ndarray:
    """(n, C*16, d) tokens -> (n, C*2*d) features from the two onset patches."""
    n, n_tok, d = tokens.shape
    if n_tok % N_PATCHES:
        raise ValueError(f"{n_tok} tokens is not a multiple of {N_PATCHES}")
    grid = tokens.reshape(n, n_tok // N_PATCHES, N_PATCHES, d)
    return grid[:, :, list(ONSET_PATCHES), :].reshape(n, -1)
