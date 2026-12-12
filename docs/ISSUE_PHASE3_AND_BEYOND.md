# Open: Phase 3 and beyond (diffusion decoding, MEG/fMRI, full scaling)

Not in this PR. Phase 1 and the EEG part of Phase 2 are shipped; the items below are open.

## Blockers found in Phases 1-2
- **Pretraining leakage (Gate 0).** THINGS-EEG2, THINGS-EEG1, THINGS-MEG and THINGS-fMRI are pretraining studies, and NeuralBench's holdout removes only 9 NOD images under THINGS names. Zero-shot results on THINGS are not clean. See docs/LEAKAGE.md. Needs a non-THINGS visual EEG set for a clean transfer check.
- **fMRI is not in the shipped path.** THINGS-fMRI (ds004192) ships volume-space ICA-betas (sub-01 voxel-wise-responses.h5, ~15.7 GB), not fs_LR CIFTI. universal-brain expects 91k fs_LR grayordinates, so a Connectome Workbench projection (volume to surface) is needed first, with the fmriprep surfaces.
- **MEG is not in the shipped path.** THINGS-MEG (ds004212) sub-BIGMEG1 is about 20 GB for the first 1,000 files and the listing was truncated. A single subject needs a session-subset plan before a cross-device test.
- **Register tokens (ablation A1c).** The registers API is not in the universal-brain repo (it comes from neuraltrain). Not run; see the Phase 1 results for the encoder forward signature.

## Phase 3: diffusion decoding and hallucination audit
- Precompute OpenCLIP ViT-H/14 embeddings for the 200 test and training THINGS images (imgs/test_images.zip and imgs/training_images.zip are on HF).
- Map EEG embeddings to CLIP space (ridge, then the residual MLP plus contrastive loss in the plan) and report 200-way retrieval in CLIP space.
- Wire predicted embeddings into frozen SDXL + IP-Adapter. Matched, shuffled and null conditions, CFG sweep.
- Budget (from the earlier estimate): the recommended arm set is about $37 of A10G; the full S=5 sweep is about $165-185. Get approval before any run over the $30 Modal cap.
- Tier 2 (MindEye2 8-metric) and Tier 3 (SEED) scoring.

## Phase 4: error analysis and packaging
- Breakdown by THINGS semantic dimensions (THINGSplus) and the release notes.

## Open decisions for the user
- Fund the fMRI and MEG work (both need data curation and more compute), or stay EEG-only.
- License: universal-brain weights are CC BY-NC 4.0; any use beyond research needs a check.
