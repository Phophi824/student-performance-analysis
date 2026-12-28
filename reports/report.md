# Student Performance Report

- Students: 500
- Mean average: 62.3%
- Pass rate: 92.8%
- At risk (average < 50 or attendance < 60%): 46

## Subject averages

| Subject | Mean | Pass rate |
|---|---|---|
| Math | 59.5 | 83.6% |
| Science | 62.4 | 89.4% |
| English | 65.1 | 95.2% |

## Tutoring comparison

| Tutoring | Students | Mean |
|---|---|---|
| No | 318 | 61.6 |
| Yes | 182 | 63.7 |

## Prediction model (linear regression, 20% test split)

- R²: 0.85
- Mean absolute error: 2.6 points (always guessing the mean: 6.7)

| Feature | Change in score per +1 unit |
|---|---|
| study_hours | +0.82 |
| attendance | +0.21 |
| sleep_hours | +1.59 |
| previous_score | +0.55 |

These are associations, not proof of cause.
