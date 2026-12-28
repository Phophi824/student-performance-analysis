import pytest

from src.analyze import add_results, load, run
from src.generate_data import generate


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "students.csv"
    generate(100).to_csv(path, index=False)
    return path


def test_generation_is_reproducible():
    assert generate(20).equals(generate(20))


def test_grades_and_risk_flags():
    df = generate(2)
    df.loc[0, ["math", "science", "english", "attendance"]] = [40, 40, 40, 90]
    df.loc[1, ["math", "science", "english", "attendance"]] = [80, 80, 80, 90]
    result = add_results(df)
    assert list(result["grade"]) == ["F", "A"]
    assert list(result["at_risk"]) == [True, False]


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    generate(10).drop(columns="math").to_csv(path, index=False)
    with pytest.raises(ValueError, match="math"):
        load(path)


def test_full_run_creates_outputs(csv_path, tmp_path):
    out = tmp_path / "out"
    run(csv_path, out)
    for name in ["report.md", "at_risk.csv", "score_distribution.png",
                 "study_vs_score.png", "correlations.png"]:
        assert (out / name).stat().st_size > 0
