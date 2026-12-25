# Bank Marketing | Call-Budget Decision Support

**Prioritize the right customers, not simply more customers.**

A machine learning project for ranking potential term-deposit subscribers under a limited outbound-call budget. Rather than maximizing classification accuracy alone, this workflow compares customer coverage, call efficiency and the trade-off between missed subscribers and unnecessary calls.

Developed as collaborative university coursework and adapted for a public portfolio.

## Project at a glance

| Data | Model development | Recommended policy | Held-out results |
|:---:|:---:|:---:|:---:|
| **4,521 customers** | **23 configurations** | **Top 15%** | **45 of 104 subscribers found** |
| 11.52% historical subscription rate | 184 model-budget policies | Random Forest | 2.90× lift, 135 calls |

The held-out results are retrospective and not a fully independent external validation; see [limitations](#limitations).

## 1. Business problem

A bank has finite outbound-call capacity. Calling every customer maximizes potential coverage but wastes resources on many customers who may not subscribe. The aim is to rank customers by subscription propensity and prioritize a limited batch.

The original data describe a Portuguese bank's telephone marketing campaigns for term deposits. The target is `y` (yes/no).

- **True positives:** potential subscribers identified within the call list.
- **False positives:** calls allocated to historical non-subscribers.
- **False negatives:** historical subscribers excluded from the call list.
- **Decision:** which fraction of customers to contact, given the trade-off between efficiency and coverage.

Accuracy is insufficient: always predicting “no” would correctly classify 88.48% of the full sample while identifying no subscribers.

## 2. Dataset and quality audit

Both the [original UCI sample](data/bank_original.csv) and the [modified coursework dataset](data/bank_modified.xlsx) are included.

| Attribute | Original | Modified |
|---|---:|---:|
| Rows | 4,521 | 4,521 |
| Columns (including target) | 17 | 17 |
| Subscribers | 521 | 521 |
| Non-subscribers | 4,000 | 4,000 |
| Actual missing cells | 0 | 452 |

The modified version introduces 90 missing job values, 136 education values, 136 balance values and 90 campaign values; 444 rows are affected. All remaining cell values and row order are identical.

Checks cover duplicates, missing/invalid targets, numeric ranges, valid calendar days and consistency of previous-contact history. The split uses 80% training (3,616 rows, 417 subscribers) and 20% test (905 rows, 104 subscribers), stratified by target with seed 42.

[Data provenance, modifications and license](data/README.md) · [Audit tables](results/01_Data_Understanding)

## 3. Exploratory data analysis

The initial quality inventory covers the complete workbook; detailed outcome-based EDA is training-only.

| Target imbalance | Subscription by age group |
|:---:|:---:|
| ![Training class distribution](results/04_Exploratory_Data_Analysis/01_target.png) | ![Age groups](results/04_Exploratory_Data_Analysis/09_age_groups.png) |
| Only 11.53% of training observations are subscribers. | The 60+ group has a 31.58% subscription rate (42/133); group size matters. |

| Previous campaign outcome | Loan status |
|:---:|:---:|
| ![Prior outcome](results/04_Exploratory_Data_Analysis/03_subscription_rate_poutcome.png) | ![Loan status](results/04_Exploratory_Data_Analysis/10_loan_status.png) |
| Previous success: 65/99 subscribed (65.66%). | Housing-loan and personal-loan groups have lower observed subscription rates. |

| Prior campaign contacts | Missingness and target |
|:---:|:---:|
| ![Prior contacts](results/04_Exploratory_Data_Analysis/11_prior_campaign_contacts.png) | ![Missingness](results/04_Exploratory_Data_Analysis/13_missingness_target.png) |
| Contact history can help prioritize customers, but associations are not causal. | Missing values are analyzed separately from the original `unknown` category. |

<details>
<summary>Additional exploratory plots</summary>

![Numeric distributions](results/04_Exploratory_Data_Analysis/02_numeric.png)

![Balance by target](results/04_Exploratory_Data_Analysis/08_balance_by_target.png)

![Correlation analysis](results/04_Exploratory_Data_Analysis/12_correlation_matrix.png)

Duration appears here only as a leakage diagnostic, not as an operational predictor.

</details>

## 4. Preprocessing and feature engineering

| Decision | Rationale |
|---|---|
| Exclude `duration` | The actual duration is unknown before a call and would leak post-contact information. |
| Use `campaign - 1` | Represents prior contacts in the current campaign before the recorded contact, assuming this count is available. |
| Treat `pdays = -1` as no history | Preserve the distinction between absence of history and an actual elapsed time. |
| Numeric imputation | Compare mean and median; the selected model uses median plus missing indicators. |
| Categorical imputation | Compare most-frequent and explicit missing category; selected model uses explicit missing plus one-hot encoding. |
| Scaling | Robust scaling for Logistic Regression and MinMax scaling for KNN; no scaling for tree models. |
| Outliers | IQR audit; compare retaining extremes against fold-fitted upper capping; selected model retains extremes. |

Engineered features include `prior_campaign_contacts`, recency bands, cleaned numeric `pdays`, `previously_contacted`, `negative_balance`, `age_over_50` and `previous_success`. Extended features are the selected Random Forest's feature set.

All learned preprocessing statistics are fitted **inside the training portion of each cross-validation fold**. Deterministic row-wise transformations do not use labels or fitted statistics.

## 5. Controlled experiments

Five diagnostics compare one factor at a time for Logistic Regression and Random Forest at a **fixed 25% call quota**, using identical stratified folds. The experiment results do not automatically modify the main candidate set.

| Experiment | LR pooled F1.5 | RF pooled F1.5 |
|---|---|---|
| Duration: excluded → included (leakage demonstration only) | 0.401 → 0.587 | 0.412 → 0.590 |
| Campaign: excluded → prior contacts retained | 0.391 → 0.401 | 0.421 → 0.412 |
| Retain extremes → upper 3-IQR cap | 0.401 → 0.408 | 0.412 → 0.412 |
| Basic → numeric → extended features | 0.413 → 0.410 → 0.401 | 0.403 → 0.410 → 0.412 |
| Numeric missing indicators: off → on | 0.394 → 0.401 | 0.410 → 0.412 |

| Leakage diagnostic | Campaign history |
|:---:|:---:|
| ![Duration experiment](results/05_Controlled_Experiments_and_Candidates/03_experiment_duration.png) | ![Campaign experiment](results/05_Controlled_Experiments_and_Candidates/04_experiment_campaign.png) |
| ![Capping experiment](results/05_Controlled_Experiments_and_Candidates/05_experiment_capping.png) | ![Feature sets experiment](results/05_Controlled_Experiments_and_Candidates/06_experiment_feature_sets.png) |

![Missing indicator experiment](results/05_Controlled_Experiments_and_Candidates/07_experiment_missing_indicator.png)

**Interpretation:** duration artificially inflates pre-call model performance; campaign history and engineered features have model-dependent effects; capping provides little improvement for RF; missing indicators modestly improve both models in this experiment. The main search retained prior contacts as an assumed available business feature, despite the RF ablation's slightly higher F1.5 without it. This is a design choice, not evidence that the feature improves every RF policy.

Both plots and table report pooled OOF F1.5; fold means and standard deviations are available in the CSV. [Full experimental results](results/05_Controlled_Experiments_and_Candidates/01_experiments_summary.csv).

## 6. Model development and validation

| Family | Configurations | Tuning focus |
|---|---:|---|
| Logistic Regression | 10 | Imputation, feature sets, regularization (C), class weights |
| Decision Tree | 6 | Depth and split criterion |
| K-Nearest Neighbors | 3 | Neighborhood size (5, 15, 30) |
| Random Forest | 2 | Depth and minimum leaf size |
| Histogram Gradient Boosting | 1 | Fixed depth-4 reference configuration |
| Dummy baseline | 1 | Prior-only scores; no feature-based discrimination |
| **Total** | **23** | |

The dummy model gives a reference ranking with ties broken by row order; it is not a genuinely randomized call-list simulation.

1. Split the dataset into 80% training and 20% held-out rows.
2. Apply the same shuffled stratified five-fold split to every candidate.
3. Fit preprocessing and the classifier on four folds and score the remaining fold.
4. Repeat until every training row has one out-of-fold (OOF) score per configuration.
5. Evaluate eight call quotas (5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%) separately within each validation batch.
6. Aggregate confusion counts across the five folds, select a feasible policy and retrain on all 3,616 training rows.

This yields **23 × 8 = 184** main candidate policies. The OOF results are selection estimates, not an unbiased nested-CV performance estimate.

### Why F1.5 and Top-K?

F1 treats precision and recall symmetrically; F2 emphasizes recall more strongly. F1.5 is a compromise that gives additional weight to finding potential subscribers without ignoring unnecessary calls.

**F-beta = (1 + beta²) × precision × recall / (beta² × precision + recall)**

With beta = 1.5, the recall emphasis is represented by beta² = 2.25 in the F-beta formula. This is a preference, not an estimated financial cost ratio.

Select the highest pooled F1.5 subject to **precision ≥ 25%** and **nominal call quota ≤ 30%**. Those bounds are illustrative operational assumptions, not bank-provided requirements.

Instead of a fixed 0.5 probability threshold, Top-K ranks a batch and calls exactly the highest-scoring floor(K × batch size) customers. This controls workload directly; score cutoffs may vary by batch.

## 7. Model selection and comparison

Best configuration per algorithm at the same 15% quota:

| Algorithm | Calls | Found | Precision | Recall | F1.5 | F2 |
|---|---:|---:|---:|---:|---:|---:|
| RF | 540 | 192 | 35.6% | 46.0% | 0.422 | 0.435 |
| HGB | 540 | 181 | 33.5% | 43.4% | 0.398 | 0.410 |
| LR | 540 | 178 | 33.0% | 42.7% | 0.391 | 0.403 |
| DT | 540 | 154 | 28.5% | 36.9% | 0.339 | 0.349 |
| KNN | 540 | 154 | 28.5% | 36.9% | 0.339 | 0.349 |
| Dummy | 540 | 62 | 11.5% | 14.9% | 0.136 | 0.140 |

![Pareto frontier](results/08_Model_Comparison/02_pareto.png)

The selected Random Forest uses 50 trees, maximum depth 10, minimum leaf size 5, positive-class weight 5 (negative-class weight 1), extended features and a 15% calling quota. It satisfies the stated constraints and achieves the highest pooled F1.5 among the main feasible policies. The Pareto chart also shows alternatives that trade call efficiency for greater coverage.

### Selected policy: validation folds

| Fold | Calls | Found | Missed | Precision | Recall | F1.5 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 108 | 35 | 49 | 32.4% | 41.7% | 0.383 |
| 2 | 108 | 37 | 46 | 34.3% | 44.6% | 0.408 |
| 3 | 108 | 46 | 37 | 42.6% | 55.4% | 0.507 |
| 4 | 108 | 39 | 44 | 36.1% | 47.0% | 0.430 |
| 5 | 108 | 35 | 49 | 32.4% | 41.7% | 0.383 |
| **Pooled** | **540** | **192** | **225** | **35.6%** | **46.0%** | **0.422** |

Mean fold F1.5 = 0.422; sample SD = 0.051. The selected policy's pooled score uses aggregate counts, not the mean of ratios.

[All 184 policies](results/06_Cross_Validation/01_all_cv_policies.csv) · [Frozen configuration](results/09_Final_Model_Training/02_frozen_configuration.json)

## 8. Calling-budget trade-off

| Precision, recall and F1.5 | Lift relative to prevalence |
|:---:|:---:|
| ![Budget tradeoff](results/08_Model_Comparison/05_budget_tradeoff.png) | ![Lift](results/08_Model_Comparison/06_lift.png) |

Training OOF results for the selected RF configuration:

| Quota | Calls | Found | Missed | Recall | Precision | Calls/subscriber |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 180 | 93 | 324 | 22.30% | 51.67% | 1.94 |
| 10% | 360 | 146 | 271 | 35.01% | 40.56% | 2.47 |
| **15% (selected)** | 540 | 192 | 225 | 46.04% | 35.56% | 2.81 |
| 20% | 720 | 212 | 205 | 50.84% | 29.44% | 3.40 |
| 25% | 901 | 233 | 184 | 55.88% | 25.86% | 3.87 |
| 30% | 1081 | 253 | 164 | 60.67% | 23.40% | 4.27 |
| 40% | 1445 | 290 | 127 | 69.54% | 20.07% | 4.98 |
| 50% | 1806 | 322 | 95 | 77.22% | 17.83% | 5.61 |

The selected quota reaches 46.04% of historical subscribers with 14.93% of training-batch calls. The small difference from exactly 15% comes from rounding down the quota within each fold. Larger budgets recover more subscribers at diminishing precision.

### Economic sensitivity and break-even

Consider the illustrative proxy **net contribution = V × subscribers found − C × calls**, where V is net contribution per additional subscription and C is cost per call. This is not a causal profit estimate; it assumes that the extra identified subscribers translate into incremental subscriptions.

For a move from 15% to 25%, the training OOF curve indicates:

| | 15% | 25% | Difference |
|---|---:|---:|---:|
| Calls | 540 | 901 | +361 |
| Subscribers found | 192 | 233 | +41 |

**Break-even V/C = 361 / 41 = 8.80×.**

If each additional captured subscriber generates more than 8.80 times the cost of a call under these assumptions, expanding from 15% to 25% improves the proxy. If the ratio is lower, the 15% policy is preferable between these two options. Neither is necessarily the true economic optimum.

## 9. Final retraining and held-out evaluation

After selecting the model and quota using training CV, the exact selected configuration is refitted on all 3,616 training rows. The remaining 905 rows are then evaluated with the frozen policy.

| Metric | Training OOF | Held-out test |
|---|---:|---:|
| Calls | 540 | 135 |
| Subscribers found | 192 | 45 |
| Subscribers missed | 225 | 59 |
| Precision | 35.56% | 33.33% |
| Recall | 46.04% | 43.27% |
| F1 | 0.401 | 0.377 |
| F1.5 | 0.422 | 0.396 |
| F2 | 0.435 | 0.408 |
| Average precision | 0.359 | 0.365 |
| ROC-AUC | 0.739 | 0.770 |
| Lift | 3.08× | 2.90× |
| Calls per subscriber | 2.81 | 3.00 |

| OOF confusion matrix | Held-out confusion matrix |
|:---:|:---:|
| ![Training OOF confusion](results/08_Model_Comparison/07_oof_confusion.png) | ![Held-out confusion](results/10_Final_Test_Evaluation/02_final_test_confusion.png) |

The held-out policy identifies 45 historical subscribers among 135 calls. A uniform random call list of that size would find approximately 15.5 subscribers in expectation at the observed 104/905 prevalence. The observed lift is 2.90×, not a causal uplift estimate.

<details>
<summary>Held-out alternative quotas (descriptive only; not used to choose the policy)</summary>

| Quota | Calls | Found | Missed | Recall | Precision | Calls/subscriber |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 45 | 22 | 82 | 21.15% | 48.89% | 2.05 |
| 10% | 90 | 36 | 68 | 34.62% | 40.00% | 2.50 |
| **15% (selected)** | 135 | 45 | 59 | 43.27% | 33.33% | 3.00 |
| 20% | 181 | 57 | 47 | 54.81% | 31.49% | 3.18 |
| 25% | 226 | 66 | 38 | 63.46% | 29.20% | 3.42 |
| 30% | 271 | 67 | 37 | 64.42% | 24.72% | 4.04 |
| 40% | 362 | 77 | 27 | 74.04% | 21.27% | 4.70 |
| 50% | 452 | 87 | 17 | 83.65% | 19.25% | 5.20 |

</details>

## 10. Feature importance

![Permutation importance](results/11_Feature_Importance_and_Insights/02_importance.png)

Permutation importance uses average-precision decrease on one training validation fold (three repeats). Month, cleaned recency, housing loan and personal loan are among the leading features in that inspection. These are model associations, not evidence of causal effects. Correlated predictors and fold selection may affect the importance estimates.

## Limitations

- The held-out rows were inspected in earlier project iterations. The final script selects policies using training-only CV, but the reported holdout cannot be presented as a never-seen independent performance estimate. A new external or prospective sample is necessary to establish generalization.
- The dataset records the last campaign contact, not the complete sequence of decisions. The pre-call interpretation of campaign count, planned date and channel needs prospective verification.
- The 25% minimum precision, 30% maximum quota and F1.5 preference are illustrative choices, not measured bank requirements.
- Experiments and candidate search are limited in scope; two RF settings do not prove global optimality.
- The economic analysis is a sensitivity calculation using historical outcomes, not a randomized estimate of incremental conversion or realized profit.
- Before deployment, validate against new campaign data, assess subgroup fairness and calibrate or validate ranking scores.

## 11. Repository and reproduction

```text
bank_marketing/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   ├── bank_original.csv
│   └── bank_modified.xlsx
├── src/
│   └── bank_marketing.py
└── results/
    ├── 01_Data_Understanding/
    ├── 02_Train_Test_Split/
    ├── 03_Outlier_Analysis/
    ├── 04_Exploratory_Data_Analysis/
    ├── 05_Controlled_Experiments_and_Candidates/
    ├── 06_Cross_Validation/
    ├── 07_Model_and_Policy_Selection/
    ├── 08_Model_Comparison/
    ├── 09_Final_Model_Training/
    ├── 10_Final_Test_Evaluation/
    └── 11_Feature_Importance_and_Insights/
```

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/bank_marketing.py
```

The default input is the modified workbook and the default output is `results/` (existing output files can be overwritten). To preserve the included results, specify a different output folder:

```bash
python src/bank_marketing.py --output reproduced_results
```

For an exploratory comparison using the original UCI file (not an independent validation dataset):

```bash
python src/bank_marketing.py --data data/bank_original.csv --output results_original
```

The saved results use Python 3.11.0, pandas 2.2.3, NumPy 2.2.4 and scikit-learn 1.6.1, with seed 42. The other dependencies are specified as compatible version ranges. The frozen model, configuration, CSV metrics and plots are included. Only load trusted joblib artifacts; use compatible dependency versions and the same feature transformations.

## Attribution

Portfolio maintainer: Halil Kaan Kaçar. Originally developed collaboratively as university coursework; individual contributor names are omitted here for privacy. AI assisted code drafting and debugging; methodology and results require human verification.

Data: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The original dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data/README.md](data/README.md) for the source and modification details. Data licensing is separate from code licensing.
