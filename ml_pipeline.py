# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
# End-to-end classification pipeline predicting passenger satisfaction.

# %%
# ==============================================================================
# Step 1: Import Libraries
# ==============================================================================
import os
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save reliably without GUI windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Fix random seed everywhere possible for reproducible splits and model training
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore", category=FutureWarning)

print("Step 1 completed: All libraries imported successfully.")
print(f"  RANDOM_STATE = {RANDOM_STATE}")
print(f"  pandas       = {pd.__version__}")
print(f"  numpy        = {np.__version__}")
print(f"  matplotlib   = {matplotlib.__version__}")
print(f"  seaborn      = {sns.__version__}")
print(f"  scikit-learn = {sklearn.__version__}")
print(f"  xgboost      = {xgboost.__version__}")
print(f"  joblib       = {joblib.__version__}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
# Resolve project root dynamically so the script runs cleanly from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "airline_passenger_satisfaction.csv"

if DEFAULT_DATA_PATH.exists():
    DATA_PATH = DEFAULT_DATA_PATH
else:
    # Auto-detect any CSV in data/ or project root if filename differs
    csv_candidates = list((PROJECT_ROOT / "data").glob("*.csv")) + list(PROJECT_ROOT.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV file found in {PROJECT_ROOT / 'data'} or {PROJECT_ROOT}")
    DATA_PATH = csv_candidates[0]

print(f"\nLoading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

print(f"\nDataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn dtypes:")
print(df.dtypes)
print("\nFirst 5 rows (head):")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(df.head())
print("\nStep 2 completed: Dataset loaded successfully.")

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
print("\n--- DataFrame .info() ---")
df.info()

print("\n--- Numeric Summary (.describe()) ---")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(df.describe().T)

print("\n--- Missing Values Per Column ---")
missing = df.isnull().sum()
print(missing[missing > 0] if (missing > 0).any() else "No missing values found.")

print(f"\n--- Duplicate Rows ---")
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate IDs: {df['ID'].duplicated().sum()}")

TARGET_COL = "Satisfaction"
print(f"\n--- Target Column ('{TARGET_COL}') Value Counts & Class Balance ---")
target_counts = df[TARGET_COL].value_counts(dropna=False)
target_pct = df[TARGET_COL].value_counts(normalize=True, dropna=False) * 100
balance_df = pd.DataFrame({"Count": target_counts, "Percentage (%)": target_pct.round(2)})
print(balance_df)

print("\n--- Unique Values of Categorical Columns ---")
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for col in cat_cols:
    vc = df[col].value_counts(dropna=False)
    print(f"\n{col} ({len(vc)} unique):")
    print(vc.to_string())

rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]
print("\n--- Zero Counts & Min/Max in 14 Service Rating Columns ---")
rating_stats = pd.DataFrame({
    "min": df[rating_cols].min(),
    "max": df[rating_cols].max(),
    "zeros_count": (df[rating_cols] == 0).sum(),
    "zeros_pct": ((df[rating_cols] == 0).mean() * 100).round(3),
})
print(rating_stats)
print("\nStep 3 completed: Initial data exploration finished.")

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
df_clean = df.copy()

# 4.1 Handle missing values in 'Arrival Delay'
# Why median? Delay distributions are heavily right-skewed (median=0.0, mean=15.09, max=1584),
# so the median avoids distortion from extreme outlier delays.
arrival_delay_median = float(df_clean["Arrival Delay"].median())
missing_before = int(df_clean["Arrival Delay"].isnull().sum())
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
print(f"\nImputed {missing_before} missing 'Arrival Delay' values with median = {arrival_delay_median}")

# 4.2 Drop duplicates
rows_before = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
rows_dropped = rows_before - len(df_clean)
print(f"Dropped {rows_dropped} duplicate rows (remaining: {len(df_clean):,})")

# 4.3 Drop pure identifier columns ('ID' carries no predictive passenger signal)
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped identifier column: 'ID'")

# 4.4 Inspect and justify treatment of 0s in 0-5 service-rating columns
# In this survey, 0 denotes 'Not Applicable' (e.g., no Wi-Fi on flight or did not use online boarding),
# whereas 1-5 are actual satisfaction ratings. Dropping rows with 0 would discard ~10%+ of valid
# passengers, and imputing 0 with the median would erase the strong 'Not Applicable' signal.
# Therefore, we KEEP 0 as-is as a distinct value ('Not Applicable') and verify its satisfaction pattern:
print("\nSatisfaction rate for score=0 ('Not Applicable') vs score=1..5 on key rating columns:")
for col in ["In-flight Wifi Service", "Online Boarding", "Ease of Online Booking", "Departure and Arrival Time Convenience"]:
    zero_mask = df_clean[col] == 0
    sat_zero = (df_clean.loc[zero_mask, TARGET_COL] == "Satisfied").mean() * 100
    sat_one = (df_clean.loc[df_clean[col] == 1, TARGET_COL] == "Satisfied").mean() * 100
    sat_five = (df_clean.loc[df_clean[col] == 5, TARGET_COL] == "Satisfied").mean() * 100
    print(f"  {col}: score=0 -> {sat_zero:5.1f}% satisfied | score=1 -> {sat_one:5.1f}% | score=5 -> {sat_five:5.1f}%")

assert df_clean.isnull().sum().sum() == 0, "Unexpected remaining missing values!"
print(f"\nStep 4 completed: Clean dataset shape is {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns (0 missing values).")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
EDA_DIR = PROJECT_ROOT / "eda_charts"
EDA_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

# Create a binary helper column solely for computing numeric satisfaction rates and correlations in EDA
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

# 5.1 Count plot of target variable
fig, ax = plt.subplots(figsize=(7, 5))
order_target = ["Neutral or Dissatisfied", "Satisfied"]
palette_target = {"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}
sns.countplot(data=df_eda, x=TARGET_COL, order=order_target, hue=TARGET_COL, palette=palette_target, legend=False, ax=ax)
total_n = len(df_eda)
for patch in ax.patches:
    count = int(patch.get_height())
    pct = count / total_n * 100
    ax.annotate(f"{count:,}\n({pct:.1f}%)", (patch.get_x() + patch.get_width() / 2, count),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Target Variable Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Passenger Count")
ax.set_ylim(0, max(df_eda[TARGET_COL].value_counts()) * 1.15)
plt.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
for ax, col in zip(axes.ravel(), cat_features):
    rate_df = (
        df_eda.groupby(col, as_index=False)["Satisfied_Flag"]
        .mean()
        .assign(Satisfaction_Pct=lambda d: d["Satisfied_Flag"] * 100)
        .sort_values("Satisfaction_Pct", ascending=False)
    )
    sns.barplot(data=rate_df, x=col, y="Satisfaction_Pct", hue=col, palette="viridis", legend=False, ax=ax)
    for patch in ax.patches:
        val = patch.get_height()
        ax.annotate(f"{val:.1f}%", (patch.get_x() + patch.get_width() / 2, val),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, 100)
fig.suptitle("Passenger Satisfaction Rate Across Categorical Segments", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda, x="Age", hue=TARGET_COL, bins=30, kde=True,
    palette=palette_target, alpha=0.45, ax=axes[0]
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df_eda, x="Flight Distance", hue=TARGET_COL, bins=35, kde=True,
    palette=palette_target, alpha=0.45, ax=axes[1]
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
plt.tight_layout()
fig.savefig(EDA_DIR / "03_age_and_distance_distributions.png", dpi=150)
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features (plus Satisfied_Flag)
numeric_cols_eda = df_eda.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_eda[numeric_cols_eda].corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
    linewidths=0.4, annot_kws={"size": 7.5}, ax=ax
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# 5.5 Bar plots showing average satisfaction (%) vs each of the 0-5 service-rating columns
fig, axes = plt.subplots(4, 4, figsize=(18, 15))
for idx, col in enumerate(rating_cols):
    ax = axes.ravel()[idx]
    score_sat = (
        df_eda.groupby(col, as_index=False)["Satisfied_Flag"]
        .mean()
        .assign(Satisfaction_Pct=lambda d: d["Satisfied_Flag"] * 100)
    )
    sns.barplot(data=score_sat, x=col, y="Satisfaction_Pct", hue=col, palette="crest", legend=False, ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
    for patch in ax.patches:
        val = patch.get_height()
        ax.annotate(f"{val:.0f}%", (patch.get_x() + patch.get_width() / 2, val + 1.5),
                    ha="center", va="bottom", fontsize=7.5)
# Hide the 2 unused subplot slots in the 4x4 grid (14 ratings total)
for extra_ax in axes.ravel()[len(rating_cols):]:
    extra_ax.set_visible(False)
fig.suptitle("Average Satisfaction Rate (%) by Service Rating Score (0–5)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"\nStep 5 completed: Saved {len(saved_charts)} EDA charts to {EDA_DIR}:")
for name in saved_charts:
    print(f"  - {name}")

# Print top correlations with Satisfied_Flag for quick inspection
top_corr = corr_matrix["Satisfied_Flag"].drop("Satisfied_Flag").sort_values(key=abs, ascending=False)
print("\nTop 8 numeric features correlated with Satisfaction:")
print(top_corr.head(8).round(4))

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df_model = df_clean.copy()

# 6.1 Encode target explicitly: Satisfied = 1, Neutral or Dissatisfied = 0
TARGET_MAPPING = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
y = df_model[TARGET_COL].map(TARGET_MAPPING).astype(int)
X_raw = df_model.drop(columns=[TARGET_COL])

# 6.2 Encode categorical features:
# - Binary features ('Gender', 'Customer Type', 'Type of Travel') have exactly 2 categories,
#   so LabelEncoder maps them cleanly to 0/1 without introducing collinear dummy columns.
# - Multi-class feature ('Class': Business, Economy, Economy Plus) has 3 categories.
#   LabelEncoder would assign alphabetical integers (Business=0, Economy=1, Economy Plus=2),
#   which places Economy between Business and Economy Plus. Using OneHotEncoder avoids
#   imposing a misleading numeric order for linear models while keeping tree splits clear.
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
ohe_cat_cols = ["Class"]

label_encoders = {}
for col in binary_cat_cols:
    le = LabelEncoder()
    X_raw[col] = le.fit_transform(X_raw[col])
    label_encoders[col] = le
    mapping_str = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"LabelEncoded '{col}': {mapping_str}")

ohe_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
class_encoded = ohe_encoder.fit_transform(X_raw[ohe_cat_cols])
class_feature_names = ohe_encoder.get_feature_names_out(ohe_cat_cols).tolist()
class_df = pd.DataFrame(class_encoded, columns=class_feature_names, index=X_raw.index)
print(f"OneHotEncoded 'Class' into columns: {class_feature_names}")

# Combine encoded features into final feature matrix X
X = pd.concat([X_raw.drop(columns=ohe_cat_cols), class_df], axis=1)
FEATURE_COLUMNS = X.columns.tolist()

# Persist encoders and feature column list for inference consistency
encoders_bundle = {
    "label_encoders": label_encoders,
    "ohe_encoder": ohe_encoder,
    "binary_cat_cols": binary_cat_cols,
    "ohe_cat_cols": ohe_cat_cols,
    "target_mapping": TARGET_MAPPING,
    "arrival_delay_median": arrival_delay_median,
}
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "feature_columns.joblib")

print(f"\nStep 6 completed: Feature matrix shape = {X.shape}, saved encoders & {len(FEATURE_COLUMNS)} feature names.")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"\nStep 7 completed: 80/20 Stratified Split")
print(f"  X_train: {X_train.shape}, y_train positive rate: {y_train.mean()*100:.2f}%")
print(f"  X_test : {X_test.shape}, y_test  positive rate: {y_test.mean()*100:.2f}%")

# %%
# ==============================================================================
# Step 8: Feature Scaling
# ==============================================================================
# Fit StandardScaler ONLY on training data to prevent test-set leakage, then transform both splits.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"\nStep 8 completed: StandardScaler fitted on X_train and saved to {MODELS_DIR / 'scaler.joblib'}")

# %%
# ==============================================================================
# Step 9: Model Building
# ==============================================================================
# Define four classifiers with sensible regularization hyperparameters to prevent overfitting.
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

print("\nTraining all 4 models on scaled training data...")
for model_name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"  [OK] Trained {model_name}")

print("\nStep 9 completed: All 4 models trained successfully.")

# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison (Including Overfit / Underfit Check)
# ==============================================================================
results = []
roc_data = {}

for model_name, model in models.items():
    # Train predictions to monitor overfitting vs underfitting
    y_train_pred = model.predict(X_train_scaled)
    train_acc = accuracy_score(y_train, y_train_pred)

    # Test predictions
    y_test_pred = model.predict(X_test_scaled)
    y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    test_auc = roc_auc_score(y_test, y_test_prob)
    gap = train_acc - test_acc

    results.append({
        "Model": model_name,
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy": round(test_acc, 4),
        "Train-Test Gap": round(gap, 4),
        "Precision": round(test_prec, 4),
        "Recall": round(test_rec, 4),
        "F1 Score": round(test_f1, 4),
        "ROC-AUC": round(test_auc, 4),
    })

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[model_name] = (fpr, tpr, test_auc)

    print(f"\n==================== {model_name} ====================")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {gap:+.4f}")
    print("Confusion Matrix (Test Set):")
    print(confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral or Dissatisfied", "Satisfied"]))

comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
print("\n--- Model Comparison Summary ---")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = models[best_model_name]
print(f"\nWINNER: {best_model_name} with Test Accuracy = {best_row['Test Accuracy']:.4f}, "
      f"F1 = {best_row['F1 Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f} "
      f"(Train-Test Gap = {best_row['Train-Test Gap']:+.4f}).")

# Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for patch in ax.patches:
    val = patch.get_height()
    if val > 0:
        ax.annotate(f"{val:.3f}", (patch.get_x() + patch.get_width() / 2, val + 0.004),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_title("Model Performance Comparison (Test Accuracy, F1 Score, ROC-AUC)", fontsize=13, fontweight="bold")
ax.set_ylabel("Score")
ax.set_ylim(0.80, 1.03)
ax.legend(title="Metric", loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# ROC Curves chart
fig, ax = plt.subplots(figsize=(8, 6))
for model_name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
ax.set_title("ROC Curves Across All 4 Classifiers", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)

print("\nStep 10 completed: Evaluation metrics and comparison charts saved.")

# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================
def get_feature_importance_df(clf, feature_names):
    """Extract sorted feature importances from tree-based or linear models."""
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_[0])
    else:
        raise ValueError("Model does not expose feature_importances_ or coef_")
    return (
        pd.DataFrame({"Feature": feature_names, "Importance": vals})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

winner_imp_df = get_feature_importance_df(best_model, FEATURE_COLUMNS)
rf_imp_df = get_feature_importance_df(models["Random Forest"], FEATURE_COLUMNS)

print(f"\nTop 10 Features — {best_model_name} (Winner):")
print(winner_imp_df.head(10).to_string(index=False))

print("\nTop 10 Features — Random Forest (Comparison):")
print(rf_imp_df.head(10).to_string(index=False))

# Plot side-by-side Top 12 feature importances: Winner vs Random Forest
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.barplot(data=winner_imp_df.head(12), x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False, ax=axes[0])
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")

sns.barplot(data=rf_imp_df.head(12), x="Importance", y="Feature", hue="Feature", palette="magma", legend=False, ax=axes[1])
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist the winning model and metadata for the FastAPI backend
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
model_metadata = {
    "best_model_name": best_model_name,
    "metrics": best_row.to_dict(),
    "comparison_table": comparison_df.to_dict(orient="records"),
    "top_features": winner_imp_df.head(10).to_dict(orient="records"),
    "feature_columns": FEATURE_COLUMNS,
}
joblib.dump(model_metadata, MODELS_DIR / "model_metadata.joblib")

print(f"\nStep 11 completed: Saved best model ({best_model_name}) and metadata to {MODELS_DIR}.")
print("Saved model artifacts:")
for artifact in sorted(p.name for p in MODELS_DIR.glob("*.joblib")):
    print(f"  - {artifact}")
