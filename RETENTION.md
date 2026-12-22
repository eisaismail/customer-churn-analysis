# If the team can review 704 accounts

The highest-scoring tenth of the IBM sample included 533 customers recorded as leaving. A uniform random queue of that size would include about 187 on average.

| Budget | Reviewed | Recorded churn | Expected at random | Lift |
|---|---:|---:|---:|---:|
| 5% | 352 | 284 | 93.4 | 3.04× |
| 10% | 704 | 533 | 186.8 | 2.85× |
| 20% | 1,408 | 905 | 373.6 | 2.42× |

Run `python -m pip install numpy pandas scikit-learn`, `python -m unittest -v test_retention` and `python retention.py` from the repository root. This is a separate logistic regression baseline alongside the R analysis. It uses five stratified folds with fold-specific encoding and scaling. Scores are pooled out of fold and ties broken with a fixed seed. No customer identifiers are used as predictors or exported. The regression test reruns the real tracked sample and fails if the published review counts change.

These data describe a sample without a verified prediction timestamp. Random folds cannot demonstrate future performance. Before deployment, freeze inputs before the churn window, evaluate on a later cohort and randomise outreach within eligible risk bands to measure incremental retention and cost. The figures above measure ranking only.
