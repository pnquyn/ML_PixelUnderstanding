# Synthetic, Augment, And Font Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the OCR-free pipeline by wiring local font priority, real train-time augmentation, and optional synthetic data integration into the existing manifest-based trainers.

**Architecture:** Keep the current trainer entrypoints and checkpoint layout intact. Extend rendering to prefer project-local fonts, extend datasets to accept optional augment callables, and let trainers optionally render and concatenate a synthetic manifest built from `synthetic_train.csv`.

**Tech Stack:** Python 3.12, PyTorch, Pillow, pandas, pytest

---

## File Structure

**Modify**

- `src/ocrfree/data/rendering.py`
- `src/ocrfree/data/datasets.py`
- `src/ocrfree/training/tokenizer_trainer.py`
- `src/ocrfree/training/predictor_trainer.py`
- `README.md`
- `tests/test_render_dataset.py`
- `tests/test_preprocessing.py`
- `tests/test_end_to_end_tokenizer.py`
- `tests/test_end_to_end_predictor.py`

### Task 1: Prefer project-local font files in rendering

**Files:**
- Modify: `src/ocrfree/data/rendering.py`
- Modify: `tests/test_render_dataset.py`

- [ ] Write a failing test for local `fonts/` priority.
- [ ] Run the focused test and confirm it fails for the expected reason.
- [ ] Implement minimal font-path priority logic.
- [ ] Re-run the focused test and confirm it passes.
- [ ] Commit.

### Task 2: Apply augmentation in training datasets

**Files:**
- Modify: `src/ocrfree/data/datasets.py`
- Modify: `tests/test_preprocessing.py`

- [ ] Write a failing test proving a provided augment function changes dataset output.
- [ ] Run the focused test and confirm it fails.
- [ ] Implement optional augment hooks in target and pair datasets.
- [ ] Re-run the focused tests and confirm they pass.
- [ ] Commit.

### Task 3: Add optional synthetic integration to tokenizer training

**Files:**
- Modify: `src/ocrfree/training/tokenizer_trainer.py`
- Modify: `tests/test_end_to_end_tokenizer.py`

- [ ] Write a failing test for tokenizer training with `synthetic_train.csv`.
- [ ] Run the focused test and confirm it fails.
- [ ] Implement synthetic render + dataset concatenation + train-time augmentation wiring.
- [ ] Re-run tokenizer end-to-end tests and confirm they pass.
- [ ] Commit.

### Task 4: Add optional synthetic integration to predictor training

**Files:**
- Modify: `src/ocrfree/training/predictor_trainer.py`
- Modify: `tests/test_end_to_end_predictor.py`

- [ ] Write a failing test for predictor training with `synthetic_train.csv`.
- [ ] Run the focused test and confirm it fails.
- [ ] Implement synthetic render + dataset concatenation + context/target augmentation wiring.
- [ ] Re-run predictor end-to-end tests and confirm they pass.
- [ ] Commit.

### Task 5: Update README and verify full suite

**Files:**
- Modify: `README.md`

- [ ] Update README for `fonts/`, train-time augment, and `--synthetic-csv`.
- [ ] Run the full test suite with `pytest -v`.
- [ ] Confirm the git worktree is clean except intended docs if any.
