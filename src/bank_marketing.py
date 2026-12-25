"""Bank Marketing Project
Halil Kaan Kaçar
Originally developed as a collaborative university coursework project.

Python 3.10+, dependencies: numpy pandas openpyxl matplotlib scikit-learn>=1.4 joblib.
"""

# SECTION 0 - IMPORTS AND PROJECT SETTINGS
from pathlib import Path
import argparse
import hashlib
import json
import sys

# Data analysis libraries
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn

# Preprocessing, classification and evaluation tools
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
    f1_score, fbeta_score, accuracy_score, average_precision_score, roc_auc_score,
    ConfusionMatrixDisplay, PrecisionRecallDisplay)
from sklearn.inspection import permutation_importance
from joblib import dump

SEED = 42
# Predeclared illustrative operational assumptions, not actual bank constraints.
BUDGETS = [.05, .10, .15, .20, .25, .30, .40, .50]
MAIN_MAX_CALL_SHARE = .30
MIN_PRECISION = .25
BETA = 1.5

# Original variables and valid values
NUM_RAW = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DAYS = dict(zip(MONTHS, [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))
EXPECTED = NUM_RAW + CAT + ["y"]
# The prediction point is immediately BEFORE a scheduled contact.
# Duration is unavailable before the call and excluded from deployable models.
# campaign includes the recorded contact; use campaign - 1 as prior contacts in
# the current campaign, assuming that count is available before the next call.
# The data contain only the recorded last contact, not all intermediate visits.
# Subtraction alone does not establish that a feature is available prospectively.
# Calendar and channel fields assume that the planned contact matches the record.


# REUSABLE LAB FUNCTIONS - FILE AND OUTPUT HELPERS
def banner(s):
    print("\n" + "="*70 + "\n" + s + "\n" + "="*70, flush=True)

def save_table(frame, out, name):
    frame.to_csv(out / (name + ".csv"), index=False)

def save_plot(out, name):
    plt.tight_layout()
    plt.savefig(out / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close()

def read_data(path):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, sep=";")
    book = pd.ExcelFile(path)
    return pd.read_excel(book, sheet_name="Data" if "Data" in book.sheet_names else 0)


# SECTION 0B - READ WORKBOOK AND SET OUTPUT PATH
p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--data",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "data" / "bank_modified.xlsx"
)
p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results")
p.add_argument(
    "--selected-budget-only",
    action="store_true",
    help="Report only the calling policy selected in training cross-validation."
)
args = p.parse_args()
results_root = args.output
results_root.mkdir(parents=True, exist_ok=True)

# Store outputs in numbered folders following the order of the code.
def section_folder(name):
    folder = results_root / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder

# Read and normalize column names
df = read_data(args.data)
df.columns = df.columns.str.strip().str.lower()

# Fingerprint based on actual values, not workbook filename.
fingerprint = hashlib.sha256(pd.util.hash_pandas_object(
    df[sorted(df.columns)],
    index=False
).values.tobytes()).hexdigest()


# SECTION 1 - DATA UNDERSTANDING AND QUALITY CHECKS
out = section_folder("01_Data_Understanding")
banner("1 | RAW DATA QUALITY AUDIT")
if set(df.columns) != set(EXPECTED):
    raise ValueError("Unexpected workbook columns.")
for c in NUM_RAW:
    if not pd.api.types.is_numeric_dtype(df[c]):
        raise ValueError("Expected numeric column: " + c)

# Logical data-quality checks
issues = {
    "duplicate rows": df.duplicated().sum(),
    "repeated predictor rows": df.drop(columns="y").duplicated().sum(),
    "missing target": df.y.isna().sum(),
    "invalid target": (~df.y.isin(["yes", "no"])).sum(),
    "invalid age": (~df.age.between(18, 110) & df.age.notna()).sum(),
    "invalid month": (~df.month.isin(MONTHS) & df.month.notna()).sum(),
    "invalid calendar day": ((df.day < 1) | (df.day > df.month.map(DAYS))).sum(),
    "negative duration": (df.duration < 0).sum(),
    "campaign below one": (df.campaign < 1).sum(),
    "pdays below -1": (df.pdays < -1).sum(),
    "negative previous": (df.previous < 0).sum(),
    "inconsistent prior contact": (((df.pdays == -1) != (df.previous == 0)) & df.pdays.notna() & df.previous.notna()).sum(),
    "outcome without history": ((df.previous == 0) & df.poutcome.notna() & (df.poutcome != "unknown")).sum(),
}

for c in ["default", "housing", "loan"]:
    issues["invalid " + c] = (~df[c].isin(["yes", "no"]) & df[c].notna()).sum()
for c in ["age", "day", "duration", "campaign", "pdays", "previous"]:
    issues["fractional " + c] = (df[c].notna() & (df[c] % 1 != 0)).sum()

# Summarize the audit and missing values
checks = pd.DataFrame({"check":list(issues), "count":list(issues.values())})
save_table(checks, out, "01_quality_checks")
missing = pd.DataFrame({
    "variable": df.columns, "dtype": df.dtypes.astype(str).values,
    "missing": df.isna().sum().values,
    "unknown": [df[c].eq("unknown").sum() for c in df]
})
save_table(missing, out, "02_missing")
df.describe(include="all").T.to_csv(out/"03_raw_descriptive.csv")
print(checks.to_string(index=False))
print(missing.to_string(index=False))
print("Negative balances (valid possible):", (df.balance < 0).sum())
# Negative account balances can be genuine overdrafts, so they are retained.

# Stop if invalid records require investigation
if any(v for k, v in issues.items() if k != "repeated predictor rows"):
    raise ValueError("Resolve flagged invalid or duplicate observations before splitting.")
if issues["repeated predictor rows"]:
    raise ValueError("Investigate repeated predictors before splitting (potential dependence).")


# SECTION 2 - STRATIFIED TRAIN / TEST SPLIT
out = section_folder("02_Train_Test_Split")
banner("2 | STRATIFIED 80/20 SPLIT")
train, holdout = train_test_split(df, test_size=.2, stratify=df.y, random_state=SEED)
train = train.reset_index(drop=True)
y = train.y.eq("yes").astype(int)
raw = train.drop(columns="y")
print("Training:", len(train), "Locked holdout:", len(holdout))
# Save the split sizes already reported in the console.
split_summary = pd.DataFrame({
    "Dataset": ["Training", "Test"],
    "Observations": [len(train), len(holdout)],
    "Share": [len(train) / len(df), len(holdout) / len(df)]
})
save_table(split_summary, out, "01_split_summary")
# Stratification preserves the subscription rate. The holdout is not used in CV.


# SECTION 3-4 - OUTLIERS AND EXPLORATORY DATA ANALYSIS
out = section_folder("03_Outlier_Analysis")
banner("3-4 | TRAINING-ONLY DATA PREPARATION AND EDA")

# Outlier analysis using IQR
numeric = train[NUM_RAW].copy()
numeric.pdays = numeric.pdays.replace(-1, np.nan)
q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
lo, hi = q1-1.5*(q3-q1), q3+1.5*(q3-q1)
stats = numeric.describe().T
stats["IQR_lower"], stats["IQR_upper"] = lo, hi
stats["IQR_flags"] = ((numeric < lo) | (numeric > hi)).sum()
stats.to_csv(out/"01_training_outliers.csv")
print('Plausible extremes retained; negative balances may be real; -1 is not days.')
print(stats.round(2).to_string())

# Target distribution and numerical histograms
out = section_folder("04_Exploratory_Data_Analysis")
t = train.assign(subscribed=train.y.eq("yes").astype(int))
print("Training prevalence:", t.subscribed.mean())
t.y.value_counts().plot.bar(title="Training class distribution")
save_plot(out, "01_target")
numeric[["age", "balance", "previous", "pdays"]].hist(bins=25, figsize=(9, 6))
save_plot(out, "02_numeric")

# Subscription rates by category
for i, c in enumerate(["poutcome", "month", "contact", "job", "education"], start=3):
    rates = t.groupby(t[c].fillna("missing")).subscribed.agg(["count", "sum", "mean"])
    rates.sort_values("mean", ascending=False).to_csv(out / f"{i:02d}_subscription_rate_{c}.csv")
    rates["mean"].sort_values().plot.barh(figsize=(8, 5), title=f"Training subscription rate by {c}")
    plt.axvline(t.subscribed.mean(), color="gray", ls="--")
    plt.xlabel("Subscription rate")
    save_plot(out, f"{i:02d}_subscription_rate_{c}")

# Account balance by subscription outcome
t.boxplot(column='balance', by='subscribed')
plt.suptitle('')
plt.yscale("symlog", linthresh=100)
save_plot(out, "08_balance_by_target")
print('Rates indicate associations, not effects; low-count categories are uncertain.')
# Customer group differences are descriptive associations, not causal effects.


# ADDITIONAL TRAINING-ONLY EDA
# A shared reference line and group counts make comparisons interpretable.
def plot_group_rates(group, name, title, xlabel):
    rates = t.groupby(group, observed=True).subscribed.agg(
        count="count", subscribers="sum", rate="mean"
    )
    rates.index.name = xlabel
    rates.to_csv(out / (name + ".csv"))
    ax = (100 * rates.rate).plot.bar(figsize=(8, 4.8), color="steelblue")
    ax.axhline(100 * t.subscribed.mean(), ls="--", color="gray", label="Training prevalence")
    ax.set(title=title, xlabel=xlabel, ylabel="Subscription rate (%)")
    for bar, n in zip(ax.patches, rates["count"]):
        ax.annotate(f"n={n}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(20, 100 * rates.rate.max() * 1.25))
    plt.xticks(rotation=0)
    plt.legend()
    save_plot(out, name)
    print(rates.round(4).to_string())


# Age groups: fixed, interpretable bins, not selected using the target.
age_group = pd.cut(t.age, [-np.inf, 24, 30, 40, 50, 59, np.inf],
                   labels=["<=24", "25-30", "31-40", "41-50", "51-59", "60+"])
plot_group_rates(age_group, "09_age_groups", "Training subscription by age group", "Age group")


# Housing and personal loans: show rates and sample sizes side by side.
loan_rows = []
for c in ["housing", "loan"]:
    for level, group in t.groupby(t[c].fillna("missing")):
        loan_rows.append(dict(Loan_type=c, Status=level, Count=len(group),
                              Subscribers=int(group.subscribed.sum()), Rate=group.subscribed.mean()))
loan_rates = pd.DataFrame(loan_rows)
save_table(loan_rates, out, "10_loan_status")
ax = (100 * loan_rates.pivot(index="Loan_type", columns="Status", values="Rate")).plot.bar(
    figsize=(7, 4.8), color=["steelblue", "darkorange"])
for container, status in zip(ax.containers, loan_rates.pivot(index="Loan_type", columns="Status", values="Rate").columns):
    counts = loan_rates[loan_rates.Status == status].set_index("Loan_type").reindex(
        loan_rates.pivot(index="Loan_type", columns="Status", values="Rate").index).Count
    ax.bar_label(container, labels=[f"n={n}" for n in counts], padding=2, fontsize=8)
ax.axhline(100 * t.subscribed.mean(), ls="--", color="gray", label="Training prevalence")
ax.set(title="Training subscription by loan status", ylabel="Subscription rate (%)", xlabel="")
plt.xticks(rotation=0)
plt.legend()
save_plot(out, "10_loan_status")


# Number of contacts in this campaign BEFORE the recorded final contact.
prior = t.campaign - 1
call_group = pd.cut(prior, [-np.inf, 0, 1, 2, 3, 4, np.inf],
                    labels=["0", "1", "2", "3", "4", "5+"]).astype(object).fillna("missing")
call_group = pd.Categorical(call_group, categories=["0", "1", "2", "3", "4", "5+", "missing"], ordered=True)
plot_group_rates(call_group, "11_prior_campaign_contacts",
                 "Training subscription by prior contacts in current campaign", "Prior contacts")


# Pearson correlations: numeric features and target (descriptive only).
# Clean sentinel pdays; include duration as an EDA-only leakage illustration.
corr_data = numeric.drop(columns="campaign").copy()
corr_data["prior_campaign_contacts"] = prior
corr_data["subscribed"] = t.subscribed
corr = corr_data.corr()
corr.to_csv(out / "12_correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Training correlations (duration: diagnostic only)")
save_plot(out, "12_correlation_matrix")


# Missingness: actual null values, distinct from the literal category 'unknown'.
missing_rows = []
for c in raw.columns[raw.isna().any()]:
    for flag, group in t.groupby(t[c].isna()):
        missing_rows.append(dict(Feature=c, Status="Missing" if flag else "Observed",
                                 Count=len(group), Subscribers=int(group.subscribed.sum()),
                                 Rate=group.subscribed.mean()))
missing_rates = pd.DataFrame(missing_rows)
if not missing_rates.empty:
    save_table(missing_rates, out, "13_missingness_target")
    pivot = missing_rates.pivot(index="Feature", columns="Status", values="Rate")
    ax = (100 * pivot).plot.bar(figsize=(8, 4.8), color=["darkorange", "steelblue"])
    for container, status in zip(ax.containers, pivot.columns):
        counts = missing_rates[missing_rates.Status == status].set_index("Feature").reindex(pivot.index).Count
        ax.bar_label(container, labels=[f"n={n}" for n in counts], padding=2, fontsize=8)
    ax.axhline(100 * t.subscribed.mean(), ls="--", color="gray", label="Training prevalence")
    ax.set(title="Training subscription by missingness", ylabel="Subscription rate (%)", xlabel="")
    plt.xticks(rotation=0)
    plt.legend()
    save_plot(out, "13_missingness_target")
else:
    print("No truly missing predictor cells in the training data.")


# REUSABLE LAB FUNCTIONS - FEATURES, CLASSIFIERS AND CV
def features(rows, kind, include_campaign=True, include_duration=False):
    # Deterministic row-wise transformations: no fitted statistics or label access.
    x = rows.drop(columns=["duration", "campaign", "y"], errors="ignore").copy()
    if include_campaign:
        x["prior_campaign_contacts"] = rows.campaign - 1
    if include_duration:
        # Diagnostic experiment ONLY. Never included in main candidate configurations.
        x["duration"] = rows.duration
    x["recency"] = pd.cut(x.pdays, [-2, -1, 90, 180, np.inf],
        labels=["no history", "0-90", "91-180", "181+"]).astype(object)
    x["pdays_clean"] = x.pop("pdays").replace(-1, np.nan)
    if kind == "basic":
        x = x.drop(columns="pdays_clean")
    elif kind == "extended":
        x["previously_contacted"] = x.previous.gt(0).where(x.previous.notna()).astype(float)
        x["negative_balance"] = x.balance.lt(0).where(x.balance.notna()).astype(float)
        x["age_over_50"] = x.age.gt(50).where(x.age.notna()).astype(float)
        x["previous_success"] = x.poutcome.eq("success").where(x.poutcome.notna()).astype(float)
    return x


def candidates():
    # Controlled preprocessing and feature comparisons plus algorithm tuning.
    opts = []
    def add(name, algorithm, **kw):
        opts.append(dict(name=name, algorithm=algorithm, kind="extended",
            impute="median", cat="missing", scale="robust", C=1, weight=5, depth=6,
            leaf=15, k=15, criterion="gini", include_campaign=True,
            include_duration=False, cap=False, indicator=True) | kw)

    # Logistic Regression: preprocessing and regularization
    for imp in ["mean", "median"]:
        for cat in ["missing", "frequent"]:
            add(f"LR {imp} {cat}", "LR", impute=imp, cat=cat)
    add("LR basic recency", "LR", kind="basic")
    add("LR numeric recency", "LR", kind="numeric")
    for C, w in [(.1, 5), (1, 1), (1, 8), (10, 5)]:
        add(f"LR C={C} weight={w}", "LR", C=C, weight=w)

    # Decision Tree: depth and splitting criterion
    for dep in [3, 6, 10]:
        for criterion in ["gini", "entropy"]:
            add(f"DT depth={dep} {criterion}", "DT", depth=dep, criterion=criterion, scale="none", weight=5)

    # K-Nearest Neighbors
    for k in [5, 15, 30]:
        add(f"KNN k={k}", "KNN", k=k, scale="minmax")

    # Random Forest
    for dep, leaf in [(5, 10), (10, 5)]:
        add(f"RF depth={dep} leaf={leaf}", "RF", depth=dep, leaf=leaf, scale="none")

    # Gradient Boosting and baseline
    add("HGB depth=4", "HGB", depth=4, scale="none")
    add("Dummy prior", "Dummy", scale="none")
    return opts


# Optional fold-fitted upper capping (3 x IQR). Not used by main candidates.
# Zero-heavy previous contacts use positive values only to learn a bound;
# no cap is applied if the IQR is zero or undefined.
class IQRCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in ["balance", "prior_campaign_contacts", "previous", "pdays_clean"]:
            if c not in X.columns:
                continue
            values = X[c].dropna()
            if c == "previous":
                values = values[values > 0]
            q1, q3 = values.quantile(.25), values.quantile(.75)
            if pd.notna(q1) and pd.notna(q3) and q3 > q1:
                self.bounds_[c] = q3 + 3 * (q3 - q1)
        return self

    def transform(self, X):
        X = X.copy()
        for c, upper in self.bounds_.items():
            X[c] = X[c].clip(upper=upper)
        return X


def model(option, x):
    num = x.select_dtypes(include="number").columns.tolist()
    cat = [c for c in x.columns if c not in num]
    steps = []
    if option.get("cap", False):
        steps.append(("cap", IQRCapper()))
    steps.append(("impute", SimpleImputer(strategy=option["impute"],
                                         add_indicator=option.get("indicator", True))))
    if option['scale'] == 'robust':
        steps.append(('scale', RobustScaler()))
    if option['scale'] == 'minmax':
        steps.append(('scale', MinMaxScaler()))

    # Categorical preprocessing
    enc = Pipeline([
        ("impute", SimpleImputer(
            strategy="constant" if option["cat"] == "missing" else "most_frequent",
            fill_value="missing"
        )),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([("num", Pipeline(steps), num), ("cat", enc, cat)])

    # Class weights and classifier configuration
    w = {0:1, 1:option["weight"]}
    a = option["algorithm"]

    if a == 'LR':
        clf = LogisticRegression(C=option['C'], class_weight=w, max_iter=2500, random_state=SEED)
    elif a == 'DT':
        clf = DecisionTreeClassifier(
            max_depth=option['depth'],
            min_samples_leaf=option['leaf'],
            criterion=option['criterion'],
            class_weight=w,
            random_state=SEED
        )
    elif a == 'KNN':
        clf = KNeighborsClassifier(n_neighbors=option['k'])
    elif a == 'RF':
        clf = RandomForestClassifier(
            n_estimators=50,
            max_depth=option['depth'],
            min_samples_leaf=option['leaf'],
            class_weight=w,
            random_state=SEED,
            n_jobs=1
        )
    elif a == 'HGB':
        clf = HistGradientBoostingClassifier(
            max_iter=40,
            max_depth=option['depth'],
            class_weight=w,
            random_state=SEED,
            early_stopping=False
        )
    else:
        clf = DummyClassifier(strategy="prior")
    return Pipeline([("preprocess", prep), ("model", clf)])


def top_predictions(prob, share):
    # Rank-based policy guarantees the batch call budget; stable tie-break by row order.
    k = max(1, int(np.floor(share*len(prob))))
    pred = np.zeros(len(prob), dtype=int)
    pred[np.argsort(-np.asarray(prob), kind="stable")[:k]] = 1
    return pred


def metrics(y, prob, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = precision_score(y, pred, zero_division=0)
    return dict(
        TN=tn, FP=fp, FN=fn, TP=tp,
        Calls=tp + fp, Call_share=(tp + fp) / len(y),
        Accuracy=accuracy_score(y, pred),
        Precision=p, Recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        F15=fbeta_score(y, pred, beta=BETA, zero_division=0),
        F2=fbeta_score(y, pred, beta=2, zero_division=0),
        AP=average_precision_score(y, prob),
        ROC_AUC=roc_auc_score(y, prob), Lift=p / np.mean(y)
    )


def oof(option, raw, y, folds, seed):
    x = features(raw, option["kind"],
                 include_campaign=option.get("include_campaign", True),
                 include_duration=option.get("include_duration", False))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    prob = np.zeros(len(y))
    fold_id = np.zeros(len(y), dtype=int)

    # Fit each model on the training part of its fold
    for i, (tr, va) in enumerate(cv.split(x, y)):
        pipe = model(option, x)
        pipe.fit(x.iloc[tr], y.iloc[tr])
        prob[va] = pipe.predict_proba(x.iloc[va])[:, 1]
        fold_id[va] = i
    return prob, fold_id


def budget_scores(y, prob, fold_id, share):
    # Rank independently WITHIN each validation batch, not across fitted models.
    pred = np.zeros(len(y), dtype=int)
    for i in np.unique(fold_id):
        ids = np.flatnonzero(fold_id == i)
        pred[ids] = top_predictions(prob[ids], share)
    return metrics(y, prob, pred), pred


def compare(raw, y, opts, folds, seed):
    rows = []
    stored = {}
    for opt in opts:
        prob, fold_id = oof(opt, raw, y, folds, seed)
        stored[opt["name"]] = (prob, fold_id)
        for share in BUDGETS:
            s, _ = budget_scores(y, prob, fold_id, share)
            rows.append({"Model":opt["name"], "Algorithm":opt["algorithm"], "Budget":share, **s})
    return pd.DataFrame(rows), stored


def select(results):
    # Maximize recall-weighted F1.5 among policies satisfying budget and precision.
    pool = results[(results.Budget <= MAIN_MAX_CALL_SHARE) & (results.Precision >= MIN_PRECISION)]
    if pool.empty:
        raise RuntimeError('No policy meets the predeclared constraints; report infeasibility, do not tune on test.')
    return pool.sort_values(
        ["F15", "Recall", "Calls", "AP", "Model"],
        ascending=[False, False, True, False, True]
    ).iloc[0]


def pareto(table):
    # Minimize calls and maximize true positives. A policy is dominated if another
    # uses no more calls and finds no fewer subscribers, with one strict improvement.
    t = table.copy()
    arr = t[["Calls", "TP"]].to_numpy()
    t["Pareto"] = [
        not np.any(
            (arr[:, 0] <= c) & (arr[:, 1] >= tp)
            & ((arr[:, 0] < c) | (arr[:, 1] > tp))
        )
        for c, tp in arr
    ]
    return t


# SECTION 5 - CONTROLLED TRAINING-ONLY EXPERIMENTS
# Compare one factor at a time using identical folds, identical model settings,
# and a fixed 25% call quota per validation fold. Reporting only: no test use,
# no automatic modification of the main candidates or final selection rule.
def run_experiments(raw, y, opts):
    baseline_lr = next(o for o in opts if o["name"] == "LR median missing")
    baseline_rf = next(o for o in opts if o["name"] == "RF depth=10 leaf=5")
    experiments = [
        ("01_duration", [("Excluded", {}), ("Included (leakage demo)", {"include_duration": True})]),
        ("02_campaign", [("Excluded", {"include_campaign": False}), ("Prior contacts", {})]),
        ("03_capping", [("Retain extremes", {}), ("Upper 3 IQR cap", {"cap": True})]),
        ("04_feature_sets", [("Basic", {"kind": "basic"}), ("Numeric", {"kind": "numeric"}),
                             ("Extended", {})]),
        ("05_missing_indicator", [("Numeric indicator off", {"indicator": False}),
                                  ("Numeric indicator on", {})])
    ]
    records, folds_records = [], []
    cache = {}
    for exp, variants in experiments:
        for base in [baseline_lr, baseline_rf]:
            for variant, changes in variants:
                option = base | changes
                key = tuple(sorted(option.items()))
                if key not in cache:
                    cache[key] = oof(option, raw, y, 5, SEED)
                prob, fold_id = cache[key]
                score, pred = budget_scores(y, prob, fold_id, .25)
                fold_f15 = []
                for i in range(5):
                    ids = np.flatnonzero(fold_id == i)
                    fs = metrics(y.iloc[ids], prob[ids], pred[ids])
                    fold_f15.append(fs["F15"])
                    folds_records.append(dict(Experiment=exp, Algorithm=base["algorithm"],
                                              Variant=variant, Fold=i+1, **fs))
                records.append(dict(Experiment=exp, Algorithm=base["algorithm"],
                                    Variant=variant, Budget=.25,
                                    F15_fold_mean=np.mean(fold_f15),
                                    F15_fold_SD=np.std(fold_f15, ddof=1), **score))
    results = pd.DataFrame(records)
    save_table(results, out, "01_experiments_summary")
    save_table(pd.DataFrame(folds_records), out, "02_experiments_fold_metrics")
    for i, (exp, variants) in enumerate(experiments, start=3):
        part = results[results.Experiment == exp]
        order = [v for v, _ in variants]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, metric, label in zip(axes, ["F15", "TP"], ["F1.5", "Subscribers found"]):
            part.pivot(index="Variant", columns="Algorithm", values=metric).reindex(order).plot.bar(
                ax=ax, color=["steelblue", "darkorange"])
            ax.set(xlabel="", ylabel=label, title=f"{label} at Top-25% (OOF)")
            ax.tick_params(axis="x", rotation=15)
            for container in ax.containers:
                ax.bar_label(container, fmt="%.3f" if metric == "F15" else "%.0f",
                             fontsize=8, padding=2)
            ax.set_ylim(0, max(1e-6, part[metric].max() * 1.2))
        fig.suptitle("Controlled experiment: " + exp)
        save_plot(out, f"{i:02d}_experiment_{exp.split('_', 1)[1]}")
        print(part[["Algorithm","Variant","Calls","TP","Precision","Recall","F1","F15","F2",
                    "AP","ROC_AUC","F15_fold_SD"]].round(4).to_string(index=False))
    return results


# SECTION 5 - CANDIDATE CONFIGURATIONS
banner("5-8 | FEATURE, MODEL AND POLICY COMPARISON")
opts = candidates()
banner("5 | CONTROLLED TRAINING-ONLY EXPERIMENTS")
out = section_folder("05_Controlled_Experiments_and_Candidates")
experiment_results = run_experiments(raw, y, opts)
byname = {o['name']: o for o in opts}
save_table(pd.DataFrame(opts), out, "08_candidate_configurations")


# SECTION 6 - STRATIFIED 5-FOLD CROSS-VALIDATION
out = section_folder("06_Cross_Validation")
banner("6 | STRATIFIED 5-FOLD CROSS-VALIDATION")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
# All models use the same training folds. Preprocessing is fit within each fold.
# Each training row receives one out-of-fold prediction per configuration.
# The 20% holdout is not involved in model or policy selection.
result, stored = compare(raw, y, opts, 5, SEED)
result = pareto(result)
save_table(result, out, "01_all_cv_policies")


# SECTION 7 - MODEL AND POLICY SELECTION
out = section_folder("07_Model_and_Policy_Selection")
banner("7 | MODEL AND POLICY SELECTION")
# Select the best feasible configuration using training OOF metrics only.
win = select(result)
opt = byname[win.Model]

# Predictions from the selected configuration
prob, fold_id = stored[win.Model]
_, pred = budget_scores(y, prob, fold_id, win.Budget)
win.to_frame("value").to_csv(out/"01_selected_policy.csv")
print("Selected configuration:", opt, "\nSelected policy:\n", win.to_string())
# Select using training CV only: F1.5 balances coverage and precision.

# Report the selected configuration's individual validation fold scores.
fold_results = []
for fold in range(5):
    ids = np.flatnonzero(fold_id == fold)
    fold_metrics = metrics(y.iloc[ids], prob[ids], pred[ids])
    fold_results.append({"Fold": fold + 1, **fold_metrics})
fold_results = pd.DataFrame(fold_results)
save_table(fold_results, out, "02_selected_cv_folds")
fold_summary = fold_results.drop(columns="Fold").agg(["mean", "std"]).T
fold_summary.to_csv(out / "03_selected_cv_summary.csv")
print(fold_results.round(4).to_string(index=False))
print("Selection uses pooled OOF metrics, not the mean of fold metrics.")


# Operational budget summary. Counts are integers; rates are percentages.
def budget_summary(curve, selected_budget):
    summary = pd.DataFrame({
        "Budget_pct": (100 * curve["Budget"]).round(1),
        "Calls": curve["Calls"].astype(int),
        "Subscribers_found": curve["TP"].astype(int),
        "Subscribers_missed": curve["FN"].astype(int),
        "Recall_pct": (100 * curve["Recall"]).round(2),
        "Precision_pct": (100 * curve["Precision"]).round(2),
        "Calls_per_subscriber": curve["Calls"].div(curve["TP"].replace(0, np.nan)).round(2),
        "Selected_in_CV": np.isclose(curve["Budget"], selected_budget)
    })
    return summary.reset_index(drop=True)


# SECTION 8 - MODEL COMPARISON AND VISUALIZATION
out = section_folder("08_Model_Comparison")
# Same-budget algorithm comparison (max 30%); controlled comparison available in CSV.
same = result[np.isclose(result.Budget, win.Budget)]
save_table(same, out, "01_same_budget_comparison")

# Pareto frontier: calls vs. subscribers found
frontier = result[result.Pareto].sort_values("Calls")
plt.scatter(result.Calls, result.TP, alpha=.25, label="Candidates")
plt.plot(frontier.Calls, frontier.TP, "o-", label="Pareto-efficient")
plt.scatter(win.Calls, win.TP, marker="*", s=150, label="Selected policy")
plt.xlabel('Calls across training validation batches')
plt.ylabel('Subscribers found')
plt.legend()
save_plot(out, "02_pareto")

# Precision, recall and F1.5 across budgets
selected_curve = result[result.Model == win.Model].sort_values("Budget")
save_table(selected_curve, out, "03_selected_budget_curve")
training_budget_summary = budget_summary(selected_curve, win.Budget)
save_table(training_budget_summary, out, "04_training_budget_summary")
print("\nTRAINING OOF: operational results by call budget")
print(training_budget_summary.to_string(index=False, na_rep="N/A"))
selected_curve.plot(x="Budget", y=["Recall", "Precision", "F15"], marker="o")
plt.axhline(MIN_PRECISION, color="gray", ls="--")
save_plot(out, "05_budget_tradeoff")

# Lift across budgets
selected_curve.plot(x="Budget", y="Lift", marker="o")
plt.axhline(1, color="gray", ls="--")
save_plot(out, "06_lift")

# OOF confusion matrix
ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1], display_labels=["No", "Yes"])
plt.title("Training OOF - Confusion Matrix")
save_plot(out, "07_oof_confusion")

# Precision-recall curve
PrecisionRecallDisplay.from_predictions(y, prob)
plt.axhline(y.mean(), ls="--", color="gray")
save_plot(out, "08_oof_PR")


# SECTION 9 - FINAL MODEL TRAINING
out = section_folder("09_Final_Model_Training")
banner("9 | RETRAIN FROZEN CONFIGURATION ON ALL TRAINING ROWS")
x = features(raw, opt['kind'], include_campaign=opt["include_campaign"],
             include_duration=opt["include_duration"])
pipe = model(opt, x)
pipe.fit(x, y)
dump(
    dict(pipeline=pipe, feature_kind=opt["kind"], budget=float(win.Budget), configuration=opt),
    out/"01_selected_model.joblib"
)

# Save exact methodology before any final evaluation.
config = dict(dataset_hash=fingerprint, seed=SEED, configuration=opt, budget=float(win.Budget),
            minimum_precision=MIN_PRECISION, maximum_call_share=MAIN_MAX_CALL_SHARE, beta=BETA,
            package_versions=dict(
                python=sys.version.split()[0],
                pandas=pd.__version__,
                numpy=np.__version__,
                sklearn=sklearn.__version__
            ))
(out/"02_frozen_configuration.json").write_text(json.dumps(config, indent=2))


# SECTION 10 - FINAL TEST SET EVALUATION
out = section_folder("10_Final_Test_Evaluation")
banner("10 | FINAL TEST SET EVALUATION")
# Evaluate the selected model and call budget on the 20% test set.
# Model selection and hyperparameter tuning are based on training CV.
# No further tuning is performed after final evaluation.
evaluation_status = "Final test evaluation: selected model and call-budget policy"
print(evaluation_status)

# Predict the holdout with the frozen model
yt = holdout.y.eq("yes").astype(int)
xt = features(holdout.drop(columns="y"), opt["kind"],
              include_campaign=opt["include_campaign"], include_duration=opt["include_duration"])
pr = pipe.predict_proba(xt)[:, 1]
pt = top_predictions(pr, win.Budget)

# Final metrics and confusion matrix
final = metrics(yt, pr, pt)
save_table(pd.DataFrame([{"Evaluation_status": evaluation_status, **final}]),
           out, "01_final_test_metrics")
cm = confusion_matrix(yt, pt, labels=[0, 1])
pd.DataFrame(cm, index=["Actual no", "Actual yes"],
             columns=["Pred no", "Pred yes"]).to_csv(out / "02_final_test_confusion.csv")
ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot()
plt.title("Final Test Set - Confusion Matrix")
save_plot(out, "02_final_test_confusion")
(out / "03_test_status.txt").write_text(evaluation_status + "\n")
print(pd.Series(final).to_string())
# Never use these metrics to change candidates, weights, features or budget.

# Describe alternative calling budgets without changing the selected model or policy.
if not args.selected_budget_only:
    final_budget_rows = []
    for share in BUDGETS:
        budget_pred = top_predictions(pr, share)
        final_budget_rows.append({"Budget": share, **metrics(yt, pr, budget_pred)})
    final_budget_curve = pd.DataFrame(final_budget_rows)
    save_table(final_budget_curve, out, "04_test_budget_curve")
    final_budget_summary = budget_summary(final_budget_curve, win.Budget)
    save_table(final_budget_summary, out, "05_test_budget_summary")
    print("\nTEST SET: operational results by call budget (descriptive only)")
    print(final_budget_summary.to_string(index=False, na_rep="N/A"))
else:
    final_budget_summary = budget_summary(
        pd.DataFrame([{"Budget": win.Budget, **final}]), win.Budget)
    save_table(final_budget_summary, out, "05_test_selected_budget_summary")
    print("\nTEST SET: selected budget only")
    print(final_budget_summary.to_string(index=False, na_rep="N/A"))


# SECTION 11 - FEATURE IMPORTANCE AND BUSINESS INSIGHTS
out = section_folder("11_Feature_Importance_and_Insights")
banner("11 | INTERPRETATION AND BUSINESS IMPLICATIONS")
# Exploratory importance on a training fold; only associations.
tr, va = next(cv.split(x, y))
inspection = model(opt, x)
inspection.fit(x.iloc[tr], y.iloc[tr])
imp = permutation_importance(
    inspection,
    x.iloc[va],
    y.iloc[va],
    scoring="average_precision",
    n_repeats=3,
    random_state=SEED,
    n_jobs=1
)

# Rank and plot feature importance
importance = pd.DataFrame({
    "Feature":x.columns,
    "Importance":imp.importances_mean,
    "SD":imp.importances_std
}).sort_values("Importance", ascending=False)
save_table(importance, out, "01_permutation_importance")
importance.head(10).sort_values("Importance").plot.barh(x="Feature", y="Importance", legend=False)
plt.xlabel('Decrease in average precision')
save_plot(out, '02_importance')

# Summarize operational results
print("OOF-selected customers:", int(win.Calls), "Subscribers found:", int(win.TP), "Missed:", int(win.FN))
print("5-Fold pooled OOF recall:", round(win.Recall, 4), "precision:", round(win.Precision, 4))
print("A fixed call budget is a prioritization rule, not evidence of causal uplift or profit.")
print("No monetary optimum without contact cost and subscription value. Constraints are assumptions.")
print("No test-based model selection. Results:", results_root.resolve())
# The bank can choose a call capacity based on recall, precision and lift.

