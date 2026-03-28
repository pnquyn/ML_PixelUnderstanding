import pandas as pd

from scripts.generate_synthetic_data import synthesize_rows


def test_synthesize_rows_keeps_language_and_ratio() -> None:
    frame = pd.DataFrame(
        [
            {
                "id": 1,
                "language": "English",
                "context": "alpha beta gamma",
                "target": "delta epsilon",
                "max_width": 320,
            },
            {
                "id": 2,
                "language": "English",
                "context": "theta iota kappa",
                "target": "lambda mu",
                "max_width": 360,
            },
        ]
    )

    rows = synthesize_rows(frame, num_samples=2, seed=7)
    assert len(rows) == 2
    assert all(row["language"] == "English" for row in rows)
    assert all(
        0.15 <= len(row["target"]) / max(1, len(row["context"]) + len(row["target"])) <= 0.30
        for row in rows
    )
