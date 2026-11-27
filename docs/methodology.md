# Methodology

This page records the decisions behind the model: what was chosen, why, and what it costs. Every number here is reproduced by `src/pipeline.py` and by the notebook.

## 1. Dataset

UCI Bank Marketing, `bank-additional-full.csv`: 41,188 phone contacts from a Portuguese retail bank, May 2008 to November 2010, ordered by contact date. 20 input columns, one binary target. Provenance, the column dictionary and the citation are in [`data/README.md`](../data/README.md).

Facts that drive the design:

| Fact | Consequence |
| --- | --- |
| 11.27% of contacts subscribed | accuracy is not a usable headline metric; PR-AUC, lift and calibration are |
| no null values, but `unknown` in five columns | imputation is the wrong tool; `unknown` is a recorded state and stays a category |
| `pdays = 999` in 96.3% of rows | a sentinel, not a distance |
| `duration` present | the length of the call being predicted; unusable before the call |
| five macroeconomic columns | shared by everyone in a campaign wave, and they drift over time |
| 12 exact duplicate rows | kept, documented; 0.03% of the data cannot move a result |
| rows ordered by date | a time-based split is possible and more honest than a random one |

## 2. What is being predicted

The production model answers one question at the moment the call list is built: **given what the bank knows about a client before dialling, how likely is this client to subscribe?**

That excludes anything produced by the call itself, which is why `duration` is dropped. It also means the model is a ranking tool, not an explanation of why people subscribe.

## 3. Feature decisions

| Decision | Reason | Cost |
| --- | --- | --- |
| Drop `duration` | only known after the call; on its own the column reaches 0.82 ROC-AUC, matching the whole production model | ROC-AUC falls from 0.944 to 0.801 for logistic regression |
| Decode `pdays = 999` into `was_contacted_before` and `days_since_last_contact` | 999 is a code for "never contacted"; as a number it is a fake outlier cluster | none; strictly more information |
| Keep `unknown` as a category | it records that the agent did not capture the field, which correlates with channel and campaign wave | slightly wider one-hot matrix |
| Keep the 12 duplicates | no client identifier, so identical rows can be different clients; 0.03% of rows | none measurable |
| Add `campaign_log1p` | `campaign` runs to 56 calls with a long right tail | none; the raw column is dropped to avoid duplication |
| Keep the five macro columns | they carry real information about the campaign wave and are available at scoring time | they encode the era, which is why section 8 exists |
| Treat `month` and `day_of_week` as nominal | seasonality is not linear, and a one-hot encoding lets any model use it | more columns than an ordinal encoding |

## 4. Preprocessing

Everything that learns from data is fitted inside a scikit-learn `Pipeline`:

* numeric: median imputation, then standardisation;
* categorical: one-hot with `handle_unknown="ignore"`;
* Naive Bayes gets its own branch, with quantile binning for numbers and ordinal codes for categories, because `CategoricalNB` needs integer codes and `GaussianNB` on one-hot dummies violates its distributional assumption.

Because the transforms live inside the pipeline, cross-validation refits them per fold. No statistic from the validation fold reaches the model.

## 5. Validation protocol

| Step | Choice | Why |
| --- | --- | --- |
| Primary split | stratified 80/20, seed 42 | comparable with published results on this dataset |
| Model selection | 5-fold stratified cross-validation on the training set only | the test set is scored once, at the end |
| Selection metric | PR-AUC (average precision) | the positive class is 11%; PR-AUC rewards finding subscribers, ROC-AUC is dominated by the 89% negatives |
| Threshold | chosen on out-of-fold training predictions, maximising expected profit | keeps the test set clean, and ties the decision to costs |
| Robustness | time-based split, first 80% of rows for training | mimics scoring next quarter's list with this year's model |
| Class imbalance | `class_weight="balanced"` by default; SMOTE tested inside the folds | compares the two approaches on equal footing |

## 6. Models

Fixed hyperparameters were used rather than an extensive search, so that the comparison measures modelling approach rather than tuning effort. They are modest and deliberately not tuned to the test set.

| Model | Configuration |
| --- | --- |
| Dummy (prior) | predicts the training base rate |
| Logistic Regression | `C=0.1`, `class_weight="balanced"`, `max_iter=2000` |
| Categorical Naive Bayes | 10 quantile bins per numeric feature, ordinal category codes |
| Random Forest | 200 trees, `min_samples_leaf=20`, `max_features="sqrt"`, `class_weight="balanced_subsample"` |
| Gradient Boosting | histogram based, `learning_rate=0.08`, `max_iter=300`, `max_leaf_nodes=31`, `l2_regularization=1.0`, early stopping on a 10% internal validation split |
| Logistic Regression + SMOTE | same linear model, SMOTE applied to the training fold only |

## 7. Threshold and economics

The threshold is not 0.5. It is the point where the expected value of one more call turns negative:

```
call if  p(subscribe) * value  >  cost
         p(subscribe) > cost / value
```

With the illustrative figures used throughout (cost 5 per contact, value 100 per subscription), the break-even probability is 0.05, and the empirically chosen threshold on out-of-fold predictions is 0.046. Both numbers describe the same trade.

The figures are illustrative, not the bank's accounts. The notebook therefore reports profit across value-to-cost ratios from 2 to 40, so the reader can locate their own case:

Total profit on the 8,238 held-out clients:

| value/cost | call everyone | top 10% by score | profit threshold |
| --- | --- | --- | --- |
| 2 | -31,910 | **280** | -20,010 |
| 5 | -17,990 | **6,880** | -7,395 |
| 10 | 5,210 | **17,880** | 13,630 |
| 20 | 51,610 | 39,880 | **55,680** |
| 40 | **144,410** | 83,880 | 139,780 |

The best policy changes with the margin, and that is the point of showing the range. When a subscription is worth little relative to a call, the campaign only works as a small, precisely targeted one: the top decile earns money while blanket calling loses it. As the margin grows, the profit threshold catches up and overtakes it, because there is no reason to stop at 10% of the list. At a ratio of 40 a subscription is worth so much that calling everyone wins on total profit, even though the top decile still uses the budget far better per call.

## 8. Drift and the time split

The data is ordered by contact date. Training on the first 80% and testing on the last 20% changes the base rate from 6.4% to 30.8%: the campaign ends in a low-interest-rate period when term deposits sold themselves.

Under that shift the ranking of models reverses. Gradient Boosting, the best model on a random split, drops to 0.652 ROC-AUC; random forest holds 0.722 and logistic regression holds 0.740. The tree ensemble can carve the macro columns into era-specific rules that stop applying, while the regularised linear model degrades more gracefully.

This is the main practical finding of the project, and it is why the recommendation is the linear model for production, with the ensemble kept as a challenger to be re-tested on each new period.

## 9. Results

Random split, held-out test set of 8,238 clients, Gradient Boosting without `duration`:

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.814 |
| PR-AUC | 0.495 (baseline 0.113) |
| Precision at 0.5 | 0.679 |
| Recall at 0.5 | 0.268 |
| Top-decile subscription rate | 53.4% (4.7x lift) |
| Share of subscribers in the top decile | 47.4% |
| Brier score | 0.074 |

## 10. Threats to validity

* **Illustrative economics.** The threshold depends on numbers that were assumed. The sensitivity table bounds the effect but does not remove it.
* **One bank, one period.** The weights do not transfer to another institution or another decade.
* **No client history.** The dataset has campaign counts but no per-client history, which is the strongest known predictor in practice.
* **Hyperparameters not tuned.** A tuned ensemble would score higher on the random split; the time split suggests that gain would not survive deployment, but that is an argument, not a measurement.
* **Duplicates kept.** If the 12 duplicates are data-entry errors, keeping them slightly overweights those attribute combinations. The effect is far below the noise floor.

## 11. Reproducing

```bash
pip install -r requirements.txt
python src/pipeline.py --data data/bank-additional-full.csv --out results
```

This writes `results/metrics.json` and `results/model_comparison.csv`. The notebook produces the same numbers plus the figures. Everything runs on a single core in about two minutes with no network access.
