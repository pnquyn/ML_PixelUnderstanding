from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


def _find_split(words: list[str]) -> int:
    best_idx = 1
    best_score = float("inf")
    for idx in range(1, len(words)):
        context = " ".join(words[:idx]).strip()
        target = " ".join(words[idx:]).strip()
        total = max(1, len(context) + len(target))
        ratio = len(target) / total
        score = 0.0 if 0.15 <= ratio <= 0.30 else min(abs(ratio - 0.15), abs(ratio - 0.30))
        if score < best_score:
            best_idx = idx
            best_score = score
    return best_idx


def synthesize_rows(frame: pd.DataFrame, num_samples: int, seed: int = 13) -> list[dict[str, object]]:
    rng = random.Random(seed)
    by_language: dict[str, list[str]] = {}
    for row in frame.to_dict(orient="records"):
        sentence = f'{row["context"]} {row["target"]}'.strip()
        by_language.setdefault(str(row["language"]), []).append(sentence)

    languages = sorted(by_language)
    rows: list[dict[str, object]] = []
    for idx in range(num_samples):
        language = languages[idx % len(languages)]
        left = rng.choice(by_language[language]).split()
        right = rng.choice(by_language[language]).split()
        merged = (left + right)[: max(len(left), 12)]
        split_idx = _find_split(merged)
        context = " ".join(merged[:split_idx]).strip()
        target = " ".join(merged[split_idx:]).strip()
        rows.append(
            {
                "id": f"syn_{idx}",
                "language": language,
                "context": context,
                "target": target,
                "max_width": max(384, 10 * len(context)),
            }
        )
    return rows


def main() -> None:
    train = pd.read_csv(Path("train.csv"))
    synthetic = pd.DataFrame(synthesize_rows(train, num_samples=4000))
    output_dir = Path("synthetic")
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(output_dir / "synthetic_train.csv", index=False)


if __name__ == "__main__":
    main()
