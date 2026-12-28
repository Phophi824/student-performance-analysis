"""Create a reproducible, synthetic student dataset (no real people)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "students.csv"


def generate(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study = rng.normal(12, 4, n).clip(0, 30)          # hours per week
    attendance = rng.normal(82, 11, n).clip(30, 100)  # percent
    sleep = rng.normal(7, 1, n).clip(4, 10)           # hours per night
    previous = rng.normal(62, 12, n).clip(20, 98)     # percent
    support = rng.choice(["No", "Yes"], n, p=[0.6, 0.4])
    ability = 0.55 * previous + 0.9 * study + 0.22 * attendance + 1.2 * sleep - 9

    df = pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
        "study_hours": study.round(1),
        "attendance": attendance.round(1),
        "sleep_hours": sleep.round(1),
        "previous_score": previous.round(1),
        "tutoring": support,
    })
    bonus = np.where(support == "Yes", 3.0, 0.0)
    for subject, offset in [("math", -3), ("science", 0), ("english", 3)]:
        score = ability + bonus + offset + rng.normal(0, 6, n)
        df[subject] = score.clip(0, 100).round(1)
    return df


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(exist_ok=True)
    generate().to_csv(DATA_PATH, index=False)
    print(f"Wrote {DATA_PATH}")
