# Student Performance Analysis

A Python project that explores what is associated with student results, flags
students who may need support, and predicts average scores.

> The included data is **synthetic**. The patterns in it were built into the
> generator, so they are a demonstration and not research findings.

## Features
- Data checks and cleaning
- Subject averages, pass rates, grades and a tutoring comparison
- At-risk list (average below 50% or attendance below 60%)
- Linear regression compared with a mean-only baseline
- Tests and GitHub Actions

## Run it
Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.generate_data      # optional: recreate the sample data
python -m src.analyze
python -m pytest
```

Results appear in `reports/`. See the [full report](reports/report.md).

![Score distribution](reports/score_distribution.png)
![Study hours vs score](reports/study_vs_score.png)
![Correlations](reports/correlations.png)

## Use your own data
```bash
python -m src.analyze --data data/private/my_students.csv --out data/private/reports
```
Columns required: `student_id, study_hours, attendance, sleep_hours,
previous_score, tutoring, math, science, english`. Scores are percentages.

Do not upload real student records to GitHub. `data/private/` is ignored by git.
The model predicts the average from information other than the subject scores,
and it should not be the only basis for decisions about a student.
