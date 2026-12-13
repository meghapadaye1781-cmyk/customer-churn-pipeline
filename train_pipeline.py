import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import ChurnFeatureEngineer


def generate_customer_data(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic dataset with demographic, transactional, and support logs."""
    rng = np.random.default_rng(random_state)
    ref_date = pd.Timestamp("2026-12-01")

    tenure_months = rng.integers(1, 60, size=n_samples)
    tx_count = np.maximum(1, (tenure_months * rng.uniform(0.4, 2.5, size=n_samples)).astype(int))
    avg_order = rng.lognormal(mean=4.0, sigma=0.5, size=n_samples)
    total_spend = np.round(tx_count * avg_order, 2)

    support_tickets = rng.poisson(lam=2.2, size=n_samples)
    unresolved_tickets = np.minimum(support_tickets, rng.binomial(support_tickets, 0.35))

    contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], size=n_samples, p=[0.55, 0.25, 0.20])
    region = rng.choice(["North", "South", "East", "West"], size=n_samples)
    plan_tier = rng.choice(["Basic", "Standard", "Enterprise"], size=n_samples, p=[0.45, 0.35, 0.20])

    days_ago_tx = rng.integers(1, 120, size=n_samples)
    days_ago_sup = rng.integers(1, 150, size=n_samples)

    # Underlying churn probability driven by domain signals
    logit = (
        -1.8
        + 1.3 * (contract_type == "Month-to-Month")
        + 0.025 * days_ago_tx
        + 0.45 * unresolved_tickets
        - 0.03 * tenure_months
        - 0.008 * avg_order
        + rng.normal(0, 0.4, size=n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(n_samples)],
        "age": rng.integers(21, 72, size=n_samples),
        "region": region,
        "plan_tier": plan_tier,
        "contract_type": contract_type,
        "tenure_months": tenure_months,
        "transaction_count": tx_count,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "unresolved_tickets": unresolved_tickets,
        "last_transaction_date": [(ref_date - pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days_ago_tx],
        "last_support_date": [(ref_date - pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days_ago_sup],
        "churn": churn,
    })

    # Inject a few realistic missing values to test pipeline imputation
    df.loc[rng.choice(n_samples, 25, replace=False), "age"] = np.nan
    df.loc[rng.choice(n_samples, 20, replace=False), "region"] = np.nan
    return df


def build_churn_pipeline() -> Pipeline:
    """Construct end-to-end feature engineering, preprocessing, selection, and model pipeline."""
    numeric_features = [
        "age",
        "tenure_months",
        "transaction_count",
        "total_spend",
        "support_tickets",
        "unresolved_tickets",
        "avg_transaction_value",
        "days_since_last_interaction",
        "transaction_frequency",
        "support_interaction_frequency",
        "unresolved_ticket_ratio",
    ]
    categorical_features = ["region", "plan_tier", "contract_type"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    pipeline = Pipeline(steps=[
        ("feature_engineering", ChurnFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("feature_selection", SelectFromModel(
            GradientBoostingClassifier(n_estimators=100, random_state=42),
            threshold="0.5*mean",
        )),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )),
    ])
    return pipeline


def main() -> None:
    print("=== Customer Churn Feature Engineering & ML Pipeline ===")
    df = generate_customer_data(n_samples=1500, random_state=42)
    print(f"[INFO] Dataset shape: {df.shape} | Churn rate: {df['churn'].mean():.2%}")

    X = df.drop(columns=["churn"])
    y = df["churn"]

    pipeline = build_churn_pipeline()

    # 5-fold Stratified Cross-Validation (prevents data leakage across folds)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"}
    cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    print("\n--- 5-Fold Cross-Validation Results ---")
    for metric in scoring:
        scores = cv_results[f"test_{metric}"]
        print(f"{metric.upper():<10}: {scores.mean():.4f} +/- {scores.std():.4f}")

    # Fit final pipeline on full training dataset and persist with joblib
    pipeline.fit(X, y)
    model_path = "churn_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    print(f"\n[INFO] Saved trained end-to-end pipeline to '{model_path}'")


if __name__ == "__main__":
    main()
