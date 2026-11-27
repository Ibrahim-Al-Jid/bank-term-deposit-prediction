# Dataset: Bank Marketing (bank-additional-full)

## Source

| Item | Value |
| --- | --- |
| Name | Bank Marketing |
| Publisher | UCI Machine Learning Repository, dataset 222 |
| Page | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| File used | `bank-additional-full.csv` |
| Rows | 41,188 |
| Input features | 20 |
| Period | May 2008 to November 2010, ordered by contact date |
| Missing values | none recorded as null; some fields carry the literal string `unknown` |

The data comes from direct phone marketing campaigns of a Portuguese retail bank. Each row is one client contact; the target `y` says whether that client subscribed to a term deposit.

## Citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The accompanying paper:

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31.

## Column dictionary

| Column | Type | Meaning | Note |
| --- | --- | --- | --- |
| `age` | integer | client age | |
| `job` | categorical | type of job | `unknown` in 0.8% of rows |
| `marital` | categorical | marital status | |
| `education` | categorical | education level | `unknown` in 4.2% of rows |
| `default` | categorical | has credit in default | `unknown` in 20.9% of rows |
| `housing` | categorical | has a housing loan | |
| `loan` | categorical | has a personal loan | |
| `contact` | categorical | contact channel (cellular, telephone) | |
| `month` | categorical | month of the last contact | |
| `day_of_week` | categorical | weekday of the last contact | |
| `duration` | integer | duration of the last contact, in seconds | **excluded from the model**, see below |
| `campaign` | integer | contacts performed during this campaign for this client | up to 56 |
| `pdays` | integer | days since the client was last contacted in a previous campaign | `999` means never contacted |
| `previous` | integer | contacts performed before this campaign for this client | |
| `poutcome` | categorical | outcome of the previous campaign | `nonexistent` if never contacted |
| `emp.var.rate` | float | employment variation rate, quarterly | macro indicator |
| `cons.price.idx` | float | consumer price index, monthly | macro indicator |
| `cons.conf.idx` | float | consumer confidence index, monthly | macro indicator |
| `euribor3m` | float | 3-month Euribor rate, daily | macro indicator |
| `nr.employed` | float | number of employees, quarterly | macro indicator |
| `y` | binary | did the client subscribe to a term deposit | target, 11.3% `yes` |

## Two columns that need care

`duration` is the length of the call being predicted. The UCI documentation says it strongly affects the target and should be discarded for a realistic predictive model: it is only known after the call ends. This repository excludes it from the production model and quantifies the cost of doing so in the notebook (section 7).

`pdays = 999` is a sentinel for "never contacted before", not a number of days. It covers 39,673 of 41,188 rows. The pipeline decodes it into `was_contacted_before` and `days_since_last_contact`.

## Licence of the data

The dataset is published by UCI for research use. The repository's MIT licence covers the code, not the data.
