# X-B2D: Phase 1-2 implementation plan

Scope shipped in this PR: Gate 0 (leakage audit), Phase 1 (EEG, universal-brain-tiny, 200-way identification, ablation A1), Phase 2 partial (EEG latent geometry: CKA, RSA, Procrustes/CORAL bridges, scaling over the four checkpoints where the EEG data allows).
Out of scope (see the open issue): diffusion decoding (Phase 3), fMRI CIFTI projection, MEG at full scale.

## Gate 0: pretraining leakage (done, see docs/LEAKAGE.md)
- universal-brain pretraining includes THINGS-EEG2 (Gifford2022Large), THINGS-EEG1 (Grootswagers2022Human), THINGS-MEG (Hebart2023ThingsMeg) and THINGS-fMRI (Hebart2023ThingsBold).
- neuralbench_holdout.py removes only the 9 NOD test images listed under THINGS names, not the 200 THINGS test concepts.
- Consequence: all "zero-shot" numbers on THINGS data are contaminated by pretraining exposure. Reported as a caveat, not hidden.

## Data (EEG, sub-01)
- HF gasparyanartur/things-eeg2: raw-eeg/sub-01/ses-0{1..4}/raw_eeg_{training,test}.npy (~13 GB), imgs/test_images.zip, imgs/training_images.zip.
- Format: object-dtype pickles, structure verified in the first Modal inspection job before the loader is trusted.

## Gate 1: within-subject 200-way identification (EEG, tiny)
- Test set: 200 concepts x 80 reps. Split reps into halves; templates from half A, identification on half B (Pearson correlation, argmax).
- Chance 0.5%. Pass: clearly above chance, reported with a bootstrap CI.
- Ablation A1: (a) continuous 8 s context, [0,0.5) and [0.5,1) s patch tokens; (b) zero-padded 1 s epoch in an 8 s buffer; (c) 4 register tokens.

## Phase 2 (EEG only, partial)
- Latent geometry across the four checkpoints (xtiny, tiny, small, base): linear CKA and RSA (200x200 RDMs) between embeddings of train vs test halves.
- Bridges between two sessions/halves of EEG as a stand-in for a second device: CORAL, orthogonal Procrustes. Reported as a proxy only.
- Not done: MEG and fMRI as the second device (see issue).

## Budget
- Modal approved up to $30. Every job sets an explicit timeout; GPU jobs use A10G. Estimated total: under $15.
