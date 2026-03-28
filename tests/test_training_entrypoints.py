from pathlib import Path


def test_readme_documents_training_commands() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "python -m ocrfree.training.tokenizer_trainer" in readme
    assert "python -m ocrfree.training.predictor_trainer" in readme
