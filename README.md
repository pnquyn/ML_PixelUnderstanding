# OCR-Free Image Completion

## Project Overview

This project solves the following OCR-free task:

- input: an image that contains the first `~80%` of a sentence
- output: an image that contains the remaining `~20%` of the sentence
- constraint: the model input must stay non-text and image-only

The current pipeline is fully image-based on the input side and image-based on the final output side:

1. `train.csv` and `val.csv` are rendered into black-background, white-text line images.
2. A `VQ-VAE` tokenizer learns a discrete latent image space for target images.
3. A predictor reads the context image and autoregressively predicts `192` image tokens for the target latent grid.
4. The tokenizer decoder converts those predicted image tokens back into the final target image.

The project now includes:

- dataset rendering scripts
- synthetic data generation helper
- preprocessing and light augmentation
- end-to-end tokenizer training
- end-to-end predictor training
- end-to-end inference CLI
- checkpoint/sample monitoring for both `train` and `val`
- Kaggle notebook instructions

## Data Format

Both `train.csv` and `val.csv` are expected to use this schema:

```text
id,language,context,target,max_width
```

Rendering requirements already implemented in the repo:

- black background
- white text
- fixed height `32`
- `Times New Roman`
- font size `24`
- image width = `max_width` from the CSV row
- project-local `fonts/` is checked before system font paths

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux or Kaggle shell

```bash
python -m venv .venv
source .venv/bin/activate
export PYTHONPATH=src
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Project Structure

```text
.
├─ scripts/
│  ├─ render_dataset.py
│  ├─ generate_synthetic_data.py
│  └─ setup_env.ps1
├─ src/ocrfree/
│  ├─ config.py
│  ├─ infer.py
│  ├─ data/
│  │  ├─ datasets.py
│  │  ├─ preprocessing.py
│  │  └─ rendering.py
│  ├─ models/
│  │  ├─ predictor.py
│  │  └─ vqvae.py
│  └─ training/
│     ├─ common.py
│     ├─ predictor_trainer.py
│     ├─ sample_viz.py
│     └─ tokenizer_trainer.py
└─ tests/
```

## Main Files

- [`scripts/render_dataset.py`](scripts/render_dataset.py) runs dataset rendering for both `train.csv` and `val.csv`.
- [`scripts/generate_synthetic_data.py`](scripts/generate_synthetic_data.py) creates synthetic rows from the existing training data.
- [`src/ocrfree/config.py`](src/ocrfree/config.py) stores fixed image sizes and font settings.
- [`src/ocrfree/data/rendering.py`](src/ocrfree/data/rendering.py) renders text into black-background, white-text images.
- [`src/ocrfree/data/preprocessing.py`](src/ocrfree/data/preprocessing.py) resizes, pads, and defines image augmentation functions.
- [`src/ocrfree/data/datasets.py`](src/ocrfree/data/datasets.py) loads rendered `context` and `target` images for training.
- [`src/ocrfree/models/vqvae.py`](src/ocrfree/models/vqvae.py) implements the image tokenizer used to encode and decode target images.
- [`src/ocrfree/models/predictor.py`](src/ocrfree/models/predictor.py) implements the context-image to image-token predictor.
- [`src/ocrfree/training/common.py`](src/ocrfree/training/common.py) contains shared seed, checkpoint, and distributed-training helpers.
- [`src/ocrfree/training/sample_viz.py`](src/ocrfree/training/sample_viz.py) builds epoch collage images for monitoring train and validation samples.
- [`src/ocrfree/training/tokenizer_trainer.py`](src/ocrfree/training/tokenizer_trainer.py) trains the `VQ-VAE` tokenizer end-to-end.
- [`src/ocrfree/training/predictor_trainer.py`](src/ocrfree/training/predictor_trainer.py) trains the autoregressive image-token predictor end-to-end.
- [`src/ocrfree/infer.py`](src/ocrfree/infer.py) reconstructs both models from checkpoints and runs inference to produce the final image output.

## Data Flow

### 1. Render images from CSV

Input:

- `train.csv`
- `val.csv`

Output:

- `renders/train/context/*.png`
- `renders/train/target/*.png`
- `renders/train/manifest.csv`
- `renders/val/context/*.png`
- `renders/val/target/*.png`
- `renders/val/manifest.csv`

Run:

```powershell
$env:PYTHONPATH = "src"
python scripts/render_dataset.py
```

### 2. Optional synthetic data generation

This script creates extra synthetic rows from existing training sentences. It does not use external text.

```powershell
$env:PYTHONPATH = "src"
python scripts/generate_synthetic_data.py
```

Default output:

- `synthetic/synthetic_train.csv`

You can keep this file separate and inject it into training later with `--synthetic-csv`.

## Model Design

### Tokenizer stage

- input: target image `1 x 32 x 384`
- model: `VQ-VAE`
- latent grid: `4 x 48`
- output: `192` image tokens

### Predictor stage

- input: context image `1 x 32 x 1024`
- encoder: vision encoder over the context image
- decoder: autoregressive Transformer decoder
- target: fixed-length `192` image-token sequence
- decoder input: `BOS + shifted target tokens`
- final output: target image decoded by the tokenizer decoder

## Checkpoint Layout

Tokenizer:

- `checkpoints/tokenizer/best.pt`
- `checkpoints/tokenizer/last.pt`
- `checkpoints/tokenizer/epoch_001.pt`
- `checkpoints/tokenizer/train_sample_ids.json`
- `checkpoints/tokenizer/val_sample_ids.json`
- `checkpoints/tokenizer/train_samples/epoch_001.png`
- `checkpoints/tokenizer/val_samples/epoch_001.png`

Predictor:

- `checkpoints/predictor/best.pt`
- `checkpoints/predictor/last.pt`
- `checkpoints/predictor/epoch_001.pt`
- `checkpoints/predictor/train_sample_ids.json`
- `checkpoints/predictor/val_sample_ids.json`
- `checkpoints/predictor/train_samples/epoch_001.png`
- `checkpoints/predictor/val_samples/epoch_001.png`

Each sample collage contains `4` fixed samples:

- tokenizer collage: `target | reconstruction | target`
- predictor collage: `context | prediction | target`

## Training

Training augmentation is active by default inside the trainers:

- tokenizer train data uses target augmentation
- predictor train data uses context augmentation and target augmentation
- validation remains clean and unaugmented

Synthetic data is optional:

- main trainer input stays `manifest.csv`
- pass `--synthetic-csv synthetic/synthetic_train.csv` to append synthetic rendered samples into the train split
- synthetic samples are rendered automatically under `--synthetic-render-dir`

### 1. Train tokenizer

```powershell
torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer --train-manifest renders\train\manifest.csv --val-manifest renders\val\manifest.csv --output-dir checkpoints\tokenizer
```

With synthetic data:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --output-dir checkpoints\tokenizer `
  --synthetic-csv synthetic\synthetic_train.csv `
  --synthetic-render-dir renders\synthetic
```

Full example with explicit hyperparameters:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --output-dir checkpoints\tokenizer `
  --epochs 30 `
  --batch-size 32 `
  --lr 1e-3 `
  --num-workers 4 `
  --save-every 1 `
  --hidden-dim 64 `
  --codebook-size 512 `
  --code-dim 64
```

Resume:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --output-dir checkpoints\tokenizer `
  --resume checkpoints\tokenizer\last.pt
```

### 2. Train predictor

```powershell
torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer --train-manifest renders\train\manifest.csv --val-manifest renders\val\manifest.csv --tokenizer-checkpoint checkpoints\tokenizer\best.pt --output-dir checkpoints\predictor
```

With synthetic data:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --tokenizer-checkpoint checkpoints\tokenizer\best.pt `
  --output-dir checkpoints\predictor `
  --synthetic-csv synthetic\synthetic_train.csv `
  --synthetic-render-dir renders\synthetic
```

Full example with explicit hyperparameters:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --tokenizer-checkpoint checkpoints\tokenizer\best.pt `
  --output-dir checkpoints\predictor `
  --epochs 40 `
  --batch-size 8 `
  --lr 3e-4 `
  --num-workers 4 `
  --save-every 1 `
  --d-model 256 `
  --num-encoder-layers 4 `
  --num-decoder-layers 4 `
  --num-heads 8
```

Resume:

```powershell
$env:PYTHONPATH = "src"
torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer `
  --train-manifest renders\train\manifest.csv `
  --val-manifest renders\val\manifest.csv `
  --tokenizer-checkpoint checkpoints\tokenizer\best.pt `
  --output-dir checkpoints\predictor `
  --resume checkpoints\predictor\last.pt
```

## Inference

### Single image

```powershell
$env:PYTHONPATH = "src"
python -m ocrfree.infer `
  --input path\to\context.png `
  --predictor-checkpoint checkpoints\predictor\best.pt `
  --tokenizer-checkpoint checkpoints\tokenizer\best.pt `
  --output path\to\predicted.png
```

### Batch manifest

```powershell
$env:PYTHONPATH = "src"
python -m ocrfree.infer `
  --manifest renders\val\manifest.csv `
  --predictor-checkpoint checkpoints\predictor\best.pt `
  --tokenizer-checkpoint checkpoints\tokenizer\best.pt `
  --output-dir predictions
```

Batch output naming is stable:

- sample id `7` -> `predictions/7.png`
- sample id `8` -> `predictions/8.png`

## Run On Kaggle

The workflow below assumes:

- your GitHub repo is public
- `train.csv` and `val.csv` are already in the repo root or uploaded into the working directory
- the notebook runtime has GPU enabled

### 1. Clone repo and install dependencies

```python
import os
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/<your-user>/<your-repo>.git"
WORKDIR = Path("/kaggle/working/model4")

if not WORKDIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(WORKDIR)], check=True)

os.chdir(WORKDIR)
subprocess.run(["python", "-m", "pip", "install", "--upgrade", "pip"], check=True)
subprocess.run(["python", "-m", "pip", "install", "-r", "requirements.txt"], check=True)
os.environ["PYTHONPATH"] = str(WORKDIR / "src")
print("PYTHONPATH =", os.environ["PYTHONPATH"])
```

### 2. Render dataset

```python
import os
import subprocess

env = os.environ.copy()
env["PYTHONPATH"] = str(Path.cwd() / "src")

subprocess.run(["python", "scripts/render_dataset.py"], check=True, env=env)
```

### 2.5 Optional synthetic CSV generation

```python
import os
import subprocess

env = os.environ.copy()
env["PYTHONPATH"] = str(Path.cwd() / "src")

subprocess.run(["python", "scripts/generate_synthetic_data.py"], check=True, env=env)
```

### 3. Train tokenizer

```python
import os
import subprocess
from pathlib import Path

env = os.environ.copy()
env["PYTHONPATH"] = str(Path.cwd() / "src")

subprocess.run(
    [
        "torchrun",
        "--nproc_per_node=2",
        "-m",
        "ocrfree.training.tokenizer_trainer",
        "--train-manifest",
        "renders/train/manifest.csv",
        "--val-manifest",
        "renders/val/manifest.csv",
        "--output-dir",
        "checkpoints/tokenizer",
        "--synthetic-csv",
        "synthetic/synthetic_train.csv",
        "--synthetic-render-dir",
        "renders/synthetic",
        "--epochs",
        "30",
        "--batch-size",
        "32",
        "--lr",
        "1e-3",
        "--num-workers",
        "2",
        "--save-every",
        "1",
    ],
    check=True,
    env=env,
)
```

### 4. Train predictor

```python
import os
import subprocess

env = os.environ.copy()
env["PYTHONPATH"] = str(Path.cwd() / "src")

subprocess.run(
    [
        "torchrun",
        "--nproc_per_node=2",
        "-m",
        "ocrfree.training.predictor_trainer",
        "--train-manifest",
        "renders/train/manifest.csv",
        "--val-manifest",
        "renders/val/manifest.csv",
        "--tokenizer-checkpoint",
        "checkpoints/tokenizer/best.pt",
        "--output-dir",
        "checkpoints/predictor",
        "--synthetic-csv",
        "synthetic/synthetic_train.csv",
        "--synthetic-render-dir",
        "renders/synthetic",
        "--epochs",
        "40",
        "--batch-size",
        "8",
        "--lr",
        "3e-4",
        "--num-workers",
        "2",
        "--save-every",
        "1",
    ],
    check=True,
    env=env,
)
```

### 5. Zip checkpoints

```python
import shutil
from pathlib import Path

checkpoint_dir = Path("checkpoints")
zip_base = Path("/kaggle/working/ocrfree_checkpoints")
archive_path = shutil.make_archive(str(zip_base), "zip", root_dir=checkpoint_dir)
print("Created:", archive_path)
```

### 6. Trigger download link for the zip

```python
from IPython.display import FileLink, display

display(FileLink("/kaggle/working/ocrfree_checkpoints.zip"))
```

If the browser does not auto-open the download dialog, click the generated link in the output cell.

## Quick End-To-End Order

1. Prepare `train.csv` and `val.csv`.
2. Run `python scripts/render_dataset.py`.
3. Train tokenizer.
4. Train predictor.
5. Run `python -m ocrfree.infer ...`.
6. Inspect `checkpoints/*/train_samples` and `checkpoints/*/val_samples`.

## Tests

Run all tests:

```powershell
$env:PYTHONPATH = "src"
pytest -v
```
