# Synthetic, Augment, And Font Integration Design

**Date:** 2026-03-28

## Goal

Complete the remaining missing pieces in the OCR-free training pipeline:

1. prefer the project-local font file in `fonts/`
2. apply augmentation in the actual training datasets, not only as unused helper functions
3. allow tokenizer and predictor training to consume synthetic data while keeping the main trainer input as `manifest.csv`

## Confirmed Constraints

- trainer entrypoints must keep `manifest.csv` as the primary training input
- synthetic source stays `synthetic_train.csv`
- validation data must remain unchanged and unaugmented
- output artifacts and checkpoints must keep the current layout
- the change should preserve the current end-to-end tokenizer, predictor, and inference CLI flows

## Design

### Font loading

`src/ocrfree/data/rendering.py` will be updated so `_load_font()` prefers local files under `fonts/` before checking system font locations. The current repository contains `fonts/Tinos-Regular.ttf`, which will be treated as the project-bundled Times-compatible serif fallback for rendering on Kaggle and other non-Windows environments.

### Real augmentation in training

`src/ocrfree/data/datasets.py` will be extended so datasets accept optional image augment callables. Training datasets will pass:

- context augmentation for predictor train data
- target augmentation for tokenizer train data
- target augmentation for predictor target images during train

Validation datasets and sample-monitoring reads will not use augmentation.

### Synthetic integration

The synthetic source of truth remains `synthetic/synthetic_train.csv` or a user-specified CSV path. Trainers will gain optional CLI flags so they can:

1. read a synthetic CSV
2. render it to a synthetic manifest if needed
3. concatenate the synthetic rendered dataset with the original train dataset

Validation still uses only `val-manifest`.

Recommended CLI additions:

- `--synthetic-csv`
- `--synthetic-render-dir`
- `--disable-synthetic`

If `--synthetic-csv` is provided and synthetic is not disabled, the trainer will ensure a rendered synthetic manifest exists under the requested render directory and then append it to the train split.

### Trainer behavior

Both tokenizer and predictor trainers will:

- keep `--train-manifest` and `--val-manifest` unchanged
- optionally build an augmented synthetic train dataset
- concatenate base train and synthetic train data before dataloader creation
- keep fixed sample collages sourced only from the base train manifest and val manifest

This keeps monitoring stable and avoids synthetic rows displacing the original fixed train examples.

## Testing

Add regression coverage for:

- project-local font selection
- dataset augmentation actually altering training samples when an augment function is provided
- synthetic dataset concatenation in tokenizer training
- synthetic dataset concatenation in predictor training

## README impact

README will be updated to explain:

- that `fonts/` is used first for rendering
- that train augmentation is active by default inside the trainers
- how to pass `--synthetic-csv` so synthetic data joins the train pipeline while `manifest.csv` remains the main trainer input
