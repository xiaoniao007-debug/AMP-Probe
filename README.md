# AmpDebias

Code accompanying **AMP-Probe**, a covariate-matched benchmark and composition diagnostic for antimicrobial peptide prediction.

## Setup

Copy `data/` from the companion Zenodo archive into a working checkout. The frozen inputs preserve the exact row order, split assignments and matched-pair identifiers used in the paper.

Use Python 3.11 and `requirements.txt` or `environment.yml`. The study used Python 3.11.18, PyTorch 2.5.1+cu121 and an NVIDIA L20 GPU. For a matching CUDA installation, install PyTorch from the cu121 index before the remaining requirements. Obtain the ESM-2 t6, t12 and t33 checkpoints from the original ESM project and place the `.pt` files in `models/`. The t33 embedding script uses fair-esm's checkpoint loader.

## Run the corrected analyses

From the repository root, run the following in order. Set `PYTHON` to select an interpreter and `CUDA_VISIBLE_DEVICES` to select a GPU.

```sh
bash scripts/reproduce_submission.sh audit
bash scripts/reproduce_submission.sh embed
bash scripts/reproduce_submission.sh benchmark
bash scripts/reproduce_submission.sh transfer
bash scripts/reproduce_submission.sh potency
bash scripts/reproduce_submission.sh report
```

The benchmark stage runs the primary matched and shuffled evaluations and Tables S4–S9. The transfer stage produces the inputs for Table S11. The potency stage reproduces the analyses in Tables S13–S15. The report stage writes Tables S8–S9, S11 and diagnostic summaries to `results/review/`. Recomputed historical comparator rows may differ from those retained in the manuscript.

The homology sensitivity check in Table S3 uses the existing t33 predictions. Run `python scripts/homology_sensitivity.py` after the benchmark stage to reproduce the test-pair exclusions and the filtered AUROCs.

## Released predictors

Run `python scripts/90_sota.py prep` and `python scripts/90_sota.py emit` to prepare the test sequence list. Use AMPidentifier v2.0.3 for the LightGBM run. Obtain predictors and trained weights from their original providers (or reproduce AMP-BERT via its official repository notebook) and use the settings in manuscript Appendix A. The iAMPCN and AMPLiT wrappers load the corresponding provider's source and weights from the wrapper directory. For FASTA-based tools, use the emitted row IDs as headers and preserve the IDs when collecting scores.

Pass each JSON row-ID-to-score map to `python scripts/90_sota.py score --tool NAME --scores FILE`. Use the tool names MACREL, amPEPpy, AMPidentifier, iAMPCN, AMPLiT and AMP-BERT. The six score records are needed for Figure 7 and can be kept under `results/sota_external/` in the working checkout.

## Additional analyses

- For the embedding geometry and Table S16 activity-cliff summaries, run `python scripts/export_embedding_geometry.py` and `python scripts/make_interpretability_figure.py` after embedding.
