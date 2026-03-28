from pathlib import Path

from ocrfree.config import CONTEXT_IMAGE_SIZE, TARGET_IMAGE_SIZE


def test_project_constants_exist() -> None:
    assert CONTEXT_IMAGE_SIZE == (32, 1024)
    assert TARGET_IMAGE_SIZE == (32, 384)


def test_readme_mentions_virtualenv() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert ".venv" in readme
    assert "pip install -r requirements.txt" in readme
