"""Analyse student performance: summaries, charts, at-risk list and a model."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ["math", "science", "english"]
FEATURES = ["study_hours", "attendance", "sleep_hours", "previous_score"]
REQUIRED = ["student_id", "tutoring", *FEATURES, *SUBJECTS]
PASS_MARK = 50


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    numeric = FEATURES + SUBJECTS
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    clean = df.dropna(subset=REQUIRED).drop_duplicates("student_id")
    if len(clean) < len(df):
        print(f"Dropped {len(df) - len(clean)} incomplete or duplicate rows")
    return clean.reset_index(drop=True)


def add_results(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["average"] = out[SUBJECTS].mean(axis=1).round(2)
    out["grade"] = pd.cut(
        out["average"], bins=[-1, 49.999, 59.999, 69.999, 74.999, 101],
        labels=["F", "D", "C", "B", "A"],
    )
    out["at_risk"] = (out["average"] < PASS_MARK) | (out["attendance"] < 60)
    return out


def train_model(df: pd.DataFrame) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["average"], test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    baseline = DummyRegressor().fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "baseline_mae": mean_absolute_error(y_test, baseline.predict(X_test)),
        "coefficients": dict(zip(FEATURES, model.coef_)),
    }


def save_charts(df: pd.DataFrame, out: Path) -> None:
    def finish(name):
        plt.tight_layout()
        plt.savefig(out / name, dpi=120)
        plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(df["average"], bins=20, edgecolor="white")
    plt.axvline(PASS_MARK, color="red", linestyle="--", label="Pass mark")
    plt.title("Distribution of average scores")
    plt.xlabel("Average (%)")
    plt.ylabel("Students")
    plt.legend()
    finish("score_distribution.png")

    plt.figure(figsize=(7, 4))
    plt.scatter(df["study_hours"], df["average"], alpha=0.5)
    plt.title("Study hours vs average score")
    plt.xlabel("Study hours per week")
    plt.ylabel("Average (%)")
    finish("study_vs_score.png")

    cols = FEATURES + ["average"]
    corr = df[cols].corr()
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    plt.title("Correlations")
    finish("correlations.png")


def write_report(df: pd.DataFrame, model: dict, out: Path) -> None:
    lines = [
        "# Student Performance Report", "",
        f"- Students: {len(df)}",
        f"- Mean average: {df['average'].mean():.1f}%",
        f"- Pass rate: {(df['average'] >= PASS_MARK).mean():.1%}",
        f"- At risk (average < {PASS_MARK} or attendance < 60%): {df['at_risk'].sum()}",
        "", "## Subject averages", "", "| Subject | Mean | Pass rate |", "|---|---|---|",
    ]
    lines += [f"| {s.title()} | {df[s].mean():.1f} | {(df[s] >= PASS_MARK).mean():.1%} |"
              for s in SUBJECTS]
    lines += ["", "## Tutoring comparison", "", "| Tutoring | Students | Mean |", "|---|---|---|"]
    for name, group in df.groupby("tutoring"):
        lines.append(f"| {name} | {len(group)} | {group['average'].mean():.1f} |")
    lines += [
        "", "## Prediction model (linear regression, 20% test split)", "",
        f"- R²: {model['r2']:.2f}",
        f"- Mean absolute error: {model['mae']:.1f} points "
        f"(always guessing the mean: {model['baseline_mae']:.1f})",
        "", "| Feature | Change in score per +1 unit |", "|---|---|",
    ]
    lines += [f"| {k} | {v:+.2f} |" for k, v in model["coefficients"].items()]
    lines += ["", "These are associations, not proof of cause.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(data_path, out_dir) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = add_results(load(data_path))
    if len(df) < 10:
        raise ValueError("Need at least 10 complete student records")
    save_charts(df, out)
    write_report(df, train_model(df), out)
    df[df["at_risk"]].sort_values("average").to_csv(out / "at_risk.csv", index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=ROOT / "data" / "students.csv")
    parser.add_argument("--out", default=ROOT / "reports")
    args = parser.parse_args()
    result = run(args.data, args.out)
    print(f"Analysed {len(result)} students. Results are in {args.out}")
