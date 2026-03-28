# OCR-Free Image Completion

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
pip install --upgrade pip
pip install -r requirements.txt
```

## Training

```powershell
torchrun --nproc_per_node=2 -m ocrfree.training.tokenizer_trainer --train-manifest renders\train\manifest.csv --val-manifest renders\val\manifest.csv --output-dir checkpoints\tokenizer
torchrun --nproc_per_node=2 -m ocrfree.training.predictor_trainer --train-manifest renders\train\manifest.csv --val-manifest renders\val\manifest.csv --tokenizer-checkpoint checkpoints\tokenizer\best.pt --output-dir checkpoints\predictor
```

## Inference

```powershell
python -m ocrfree.infer --input path\to\context.png --predictor-checkpoint checkpoints\predictor\best.pt --tokenizer-checkpoint checkpoints\tokenizer\best.pt --output path\to\predicted.png
```
