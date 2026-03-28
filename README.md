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
python -m ocrfree.training.tokenizer_trainer --manifest renders\train\manifest.csv
python -m ocrfree.training.predictor_trainer --manifest renders\train\manifest.csv --tokenizer-checkpoint checkpoints\tokenizer\best.pt
```
