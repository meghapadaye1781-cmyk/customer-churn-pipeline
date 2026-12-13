import joblib
import pandas as pd


def main() -> None:
    model_path = "churn_pipeline.joblib"
    pipeline = joblib.load(model_path)
    print(f"[INFO] Loaded production pipeline from '{model_path}'")

    # Sample unseen customer records with raw fields
    new_customers = pd.DataFrame([
        {
            "customer_id": "CUST-90001",
            "age": 34,
            "region": "North",
            "plan_tier": "Basic",
            "contract_type": "Month-to-Month",
            "tenure_months": 3,
            "transaction_count": 2,
            "total_spend": 75.00,
            "support_tickets": 4,
            "unresolved_tickets": 3,
            "last_transaction_date": "2026-09-10",
            "last_support_date": "2026-11-28",
        },
        {
            "customer_id": "CUST-90002",
            "age": 48,
            "region": "West",
            "plan_tier": "Enterprise",
            "contract_type": "Two Year",
            "tenure_months": 36,
            "transaction_count": 48,
            "total_spend": 6420.00,
            "support_tickets": 1,
            "unresolved_tickets": 0,
            "last_transaction_date": "2026-11-29",
            "last_support_date": "2026-06-15",
        },
        {
            "customer_id": "CUST-90003",
            "age": None,
            "region": "East",
            "plan_tier": "Standard",
            "contract_type": "Month-to-Month",
            "tenure_months": 10,
            "transaction_count": 8,
            "total_spend": 410.00,
            "support_tickets": 2,
            "unresolved_tickets": 1,
            "last_transaction_date": "2026-10-20",
            "last_support_date": "2026-11-15",
        },
    ])

    predictions = pipeline.predict(new_customers)
    probabilities = pipeline.predict_proba(new_customers)[:, 1]

    results = new_customers[["customer_id", "contract_type", "tenure_months"]].copy()
    results["churn_probability"] = probabilities.round(4)
    results["predicted_churn"] = predictions
    results["risk_level"] = pd.cut(
        results["churn_probability"],
        bins=[-0.01, 0.30, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    print("\n--- Inference Results on New Customers ---")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
