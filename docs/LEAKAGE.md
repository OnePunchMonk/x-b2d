# Gate 0: pretraining leakage audit

Source: facebookresearch/universal-brain @ 8bb91c7 (main), files `universal_brain/configs/{eeg,meg,fmri}.yaml` and `universal_brain/neuralbench_holdout.py`.

| THINGS dataset | Where it enters pretraining | Holdout that applies |
|---|---|---|
| THINGS-EEG2 (`Gifford2022Large`) | `eeg.yaml`: `thingseeg2`, `*other` template | NeuralBench test windows and validation subjects (strict template). Image test set: only the 9 `_NOD_IN_THINGS` images. |
| THINGS-EEG1 (`Grootswagers2022Human`) | `eeg.yaml`: `thingseeg1` | same as above |
| THINGS-MEG (`Hebart2023ThingsMeg`) | `meg.yaml`: `things`, `*strict` | NeuralBench test windows and validation subjects. Image test set: the 9 `_NOD_IN_THINGS` images. |
| THINGS-fMRI (`Hebart2023ThingsBold`) | `fmri.yaml`: `hebart2023things` study import | Only the 9 `_NOD_IN_THINGS` images in the NOD mapping. |

## Consequences
- The 200 THINGS test concepts are not removed from pretraining. Released checkpoints (v0.1) have seen THINGS recordings of the same device, possibly the same subjects.
- Any "zero-shot" result on THINGS is therefore not a clean transfer test. Results are reported with this caveat.
- Mitigation available now: none that removes the exposure from the released weights. The remaining option is a second, non-THINGS EEG visual set for a clean check (follow-up, in the issue).
