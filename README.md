# Bank Term Deposit Subscription Prediction

**English** | [العربية](README.ar.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning project that ranks bank clients by how likely they are to subscribe to a term deposit, so a phone campaign can spend its calls on the clients most worth calling. Built on the UCI Bank Marketing dataset (41,188 contacts from a Portuguese retail bank, 2008 to 2010).

The project is written as a decision tool, not a leaderboard entry: the notebook measures what the targeting is worth, at what call volume, and how much of that value survives when the model is tested on a later period it has never seen.

## At a glance

| Item | Value |
| --- | --- |
| Task | Binary classification (subscribe / not) |
| Dataset | UCI Bank Marketing, `bank-additional-full.csv` |
| Rows | 41,188 |
| Positive class | 11.27% |
| Features used | 20, built from 19 raw columns |
| Models compared | Dummy baseline, Logistic Regression, Categorical Naive Bayes, Random Forest, Gradient Boosting, Logistic Regression + SMOTE |
| Selected model | Gradient Boosting (histogram based) |
| Held-out ROC-AUC | 0.814 |
| Held-out PR-AUC | 0.495 (baseline 0.113) |
| Top-decile lift | 4.7x, 47% of all subscribers from 10% of calls |
| Licence | MIT |

## The problem

A bank runs outbound campaigns to sell term deposits. Calling every client is expensive and most calls end in a no. Calling nobody costs nothing and earns nothing. The useful question sits in between: given a list and a limited number of agents, who should be called first, and when should the campaign stop?

That framing drives every choice in this repository:

* the metric is PR-AUC and lift, not accuracy, because the positive class is 11% of the data;
* the model does not use `duration` (call length), because it is only known after the call;
* the decision threshold comes from the campaign economics rather than from 0.5;
* the model is also tested on a later time period, because that is what deployment looks like.

## Results

Held-out test set, 8,238 clients, stratified random split. Gradient Boosting, `duration` excluded.

| Metric | At threshold 0.50 | At the profit threshold (0.046) |
| --- | --- | --- |
| ROC-AUC | 0.814 | 0.814 |
| PR-AUC | 0.495 | 0.495 |
| Precision | 0.679 | 0.148 |
| Recall | 0.268 | 0.906 |
| F1 | 0.385 | 0.254 |
| Accuracy | 0.903 | 0.402 |
| Clients contacted | 367 | 5,684 |

Both columns describe the same model. The left one is precise and reaches a quarter of the subscribers; the right one reaches almost all of them at the cost of many more calls. Which is correct depends on the value of a subscription against the price of a call, and the notebook shows the crossover.

Targeting value on the same test set:

| Policy | Subscription rate | Lift | Share of all subscribers reached |
| --- | --- | --- | --- |
| Call everyone | 11.3% | 1.0x | 100% |
| Top 10% by score | 53.4% | 4.7x | 47.4% |
| Top 20% by score | 37.7% | 3.3x | 66.9% |

Model comparison, 5-fold cross-validation on the training set:

| Model | ROC-AUC | PR-AUC |
| --- | --- | --- |
| Gradient Boosting | 0.798 | 0.468 |
| Random Forest | 0.793 | 0.464 |
| Logistic Regression (class weighted) | 0.789 | 0.442 |
| Logistic Regression + SMOTE | 0.787 | 0.442 |
| Categorical Naive Bayes | 0.781 | 0.409 |
| Dummy (prior) | 0.500 | 0.113 |

Time-based validation, trained on the first 80% of contacts and tested on the last 20%:

| Model | ROC-AUC | PR-AUC | PR-AUC over baseline |
| --- | --- | --- | --- |
| Logistic Regression | 0.740 | 0.539 | 1.75x |
| Random Forest | 0.722 | 0.518 | 1.68x |
| Gradient Boosting | 0.652 | 0.444 | 1.44x |

The ranking reverses out of period. The tree ensemble wins on a random split and loses on a time split, because it learns era-specific rules from the macroeconomic columns. For a campaign that runs next quarter, the linear model is the safer production choice, and that is the recommendation this project ends on.

## Why this version is different

The first version of this project reported 93.0% accuracy and 0.98 ROC-AUC. Both numbers came from two mistakes that are easy to make and easy to miss:

| Problem | What it did to the result | What this repository does |
| --- | --- | --- |
| SMOTE applied before the train/test split | synthetic copies of test rows sat in the training set | resampling and scaling happen inside the pipeline, fitted on training folds only |
| `duration` used as a feature | the label is close to a copy of the call length | excluded, with the cost measured (0.944 to 0.801 ROC-AUC) |
| `pdays = 999` kept as a number | a 39,673-row spike of "999 days" | decoded into a contact flag plus real days |
| `fillna` on a table with no nulls | no effect, and `unknown` left untreated | `unknown` kept as its own category |
| Accuracy as the headline | 88.7% is free by predicting "no" | PR-AUC, lift, calibration and profit |
| Threshold fixed at 0.5 | an arbitrary cost ratio | chosen on out-of-fold predictions from stated economics |

The notebook reproduces the original protocol side by side with the honest one (section 7), so the difference is visible rather than asserted.

## Repository contents

```
.
├── notebooks/
│   └── 01_bank_term_deposit_prediction.ipynb   Full analysis, executed, with outputs
├── src/
│   └── pipeline.py                             Reusable pipeline and CLI that reproduces the results
├── data/
│   ├── bank-additional-full.csv                Dataset as published by UCI
│   └── README.md                               Column dictionary, provenance, citation
├── results/
│   ├── metrics.json                            Every headline number, machine readable
│   ├── model_comparison.csv                    Cross-validation table
│   └── *.png                                   Figures exported by the notebook
├── docs/
│   └── methodology.md                          Decisions, validation protocol and limits
├── README.md
├── README.ar.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## How to run

```bash
git clone https://github.com/Ibrahim-Al-Jid/bank-term-deposit-prediction.git
cd bank-term-deposit-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Reproduce the numbers without opening the notebook:

```bash
python src/pipeline.py --data data/bank-additional-full.csv --out results
```

Or run the notebook:

```bash
jupyter lab notebooks/01_bank_term_deposit_prediction.ipynb
```

The notebook runs end to end in about two minutes on a single core and needs no network access.

## Notebook walkthrough

| Section | What it covers |
| --- | --- |
| 1 to 3 | Setup, loading, data audit, target balance, encoded values |
| 4 to 5 | Feature engineering, exploratory checks, the `duration` evidence |
| 6 to 7 | Split protocol, preprocessing, leakage demonstration |
| 8 to 9 | Cross-validated model comparison, threshold selection from economics |
| 10 to 12 | Confusion matrix, ROC, precision-recall, calibration, decile lift, profit |
| 13 | Permutation importance grouped by original feature |
| 14 | Time-based validation and drift |
| 15 | PCA as a variance diagnostic, and why it is not used to model |
| 16 | Findings, limits and next steps |

## Methodology

The full set of decisions, including why each one was made and what it costs, is in [`docs/methodology.md`](docs/methodology.md).

## Limits

* The campaign economics (5 per contact, 100 per subscription) are illustrative. The threshold should be recomputed with the bank's real margin, and the profit table shows how far the answer moves.
* The data covers 2008 to 2010 in one bank. The pipeline is reusable, the fitted weights are not.
* Out of period the model's lift roughly halves. Any deployment needs monitoring and periodic refits.
* The model does not model contact fatigue, channel cost differences, or client value beyond the first deposit.

## Data

Bank Marketing dataset, UCI Machine Learning Repository, dataset 222, published by S. Moro, P. Cortez and P. Rita.

> Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The MIT licence covers the code in this repository, not the data.

## Licence

MIT, see [LICENSE](LICENSE).
