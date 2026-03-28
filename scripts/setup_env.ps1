python -m venv .venv
. .\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
