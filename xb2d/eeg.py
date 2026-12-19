"""THINGS-EEG2 session streams -> MNE Raw with trigger onsets.

Each file is a dict: ``raw_eeg_data`` (64, T) at 1000 Hz (63 EEG channels plus the
``stim`` trigger channel), ``ch_names``, ``sfreq``. Only the EEG channels are kept.
"""

from __future__ import annotations

import numpy as np

STIM = "stim"
MONTAGE = "colin27_1005"  # MNI-based (colin27) positions, the montage universal-brain's tests use
# The stream is already in volts (median |x| about 1e-5). This factor therefore makes the fif
# values 1e-6 of the stream. The processor's per-channel RobustScaler cancels the constant,
# so encoder inputs are unaffected; raw amplitudes in the fif are not in microvolts.
UNIT_SCALE = 1e-6


def load_stream(npy_path: str) -> dict:
    """Load one session file. Needs allow_pickle: only use on files you trust."""
    item = np.load(npy_path, allow_pickle=True).item()
    names = [str(n) for n in item["ch_names"]]
    data = np.asarray(item["raw_eeg_data"], dtype=np.float64)
    if data.shape[0] != len(names):
        raise ValueError(f"{npy_path}: {data.shape[0]} rows but {len(names)} channel names")
    return {"names": names, "data": data, "sfreq": float(item["sfreq"])}


def trigger_onsets(stream: dict) -> tuple[np.ndarray, np.ndarray]:
    """Sample indices and integer codes of every trigger onset on the stim channel."""
    stim = stream["data"][stream["names"].index(STIM)]
    changes = np.flatnonzero(np.diff(stim) != 0) + 1
    onsets = changes[stim[changes] != 0]
    return onsets, stim[onsets].astype(int)


def to_raw(stream: dict):
    """MNE RawArray of the EEG channels that have a position in MONTAGE."""
    import mne

    names = stream["names"]
    eeg_idx = [i for i, n in enumerate(names) if n != STIM]
    ch_names = [names[i] for i in eeg_idx]
    positions = mne.channels.make_standard_montage(MONTAGE).get_positions()["ch_pos"]
    keep = [i for i, n in zip(eeg_idx, ch_names) if n in positions]
    dropped = sorted(set(names) - {STIM} - {names[i] for i in keep})
    info = mne.create_info([names[i] for i in keep], stream["sfreq"], ch_types="eeg")
    raw = mne.io.RawArray(stream["data"][keep] * UNIT_SCALE, info, verbose=False)
    raw.set_montage(MONTAGE, on_missing="ignore", verbose=False)
    return raw, dropped
