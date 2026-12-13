import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer that derives domain-specific churn features
    from raw demographic, transactional, and customer support fields.
    """

    def __init__(self, reference_date: str | None = None):
        self.reference_date = reference_date

    def fit(self, X: pd.DataFrame, y=None):
        if self.reference_date is not None:
            self.ref_dt_ = pd.to_datetime(self.reference_date)
        else:
            last_tx = pd.to_datetime(X["last_transaction_date"])
            last_sup = pd.to_datetime(X["last_support_date"])
            self.ref_dt_ = max(last_tx.max(), last_sup.max()) + pd.Timedelta(days=1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Parse dates safely
        last_tx_dt = pd.to_datetime(df["last_transaction_date"])
        last_sup_dt = pd.to_datetime(df["last_support_date"])
        tenure_months = np.maximum(df["tenure_months"], 1)

        # 1. Average Transaction Value
        df["avg_transaction_value"] = df["total_spend"] / np.maximum(df["transaction_count"], 1)

        # 2. Days Since Last Interaction (most recent activity across billing or support)
        days_since_tx = (self.ref_dt_ - last_tx_dt).dt.days.clip(lower=0)
        days_since_sup = (self.ref_dt_ - last_sup_dt).dt.days.clip(lower=0)
        df["days_since_last_interaction"] = np.minimum(days_since_tx, days_since_sup)

        # 3. Transaction & Support Interaction Frequency (monthly rates)
        df["transaction_frequency"] = df["transaction_count"] / tenure_months
        df["support_interaction_frequency"] = df["support_tickets"] / tenure_months

        # 4. Unresolved Ticket Ratio (service friction indicator)
        df["unresolved_ticket_ratio"] = df["unresolved_tickets"] / np.maximum(df["support_tickets"], 1)

        # Drop raw date strings and identifier columns before downstream preprocessing
        drop_cols = ["customer_id", "last_transaction_date", "last_support_date"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        return df
