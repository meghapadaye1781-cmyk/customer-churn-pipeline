# Custom Feature Engineering Pipeline for Customer Churn Prediction

An end-to-end, leakage-free machine learning pipeline built with `scikit-learn` and `joblib` to transform raw demographic, transactional, and support data into churn risk predictions.

## Engineered Features (`features.py`)
- **`avg_transaction_value`**: Total spend divided by transaction count to capture customer monetary value.
- **`days_since_last_interaction`**: Days elapsed since the customer's most recent purchase or support interaction.
- **`transaction_frequency` & `support_interaction_frequency`**: Monthly normalized activity and support contact rates adjusted for customer tenure.
- **`unresolved_ticket_ratio`**: Proportion of support tickets left unresolved to capture customer friction.

## Pipeline Architecture (`train_pipeline.py`)
1. **`ChurnFeatureEngineer`**: Custom `BaseEstimator` / `TransformerMixin` computing domain features inside every cross-validation fold.
2. **`ColumnTransformer`**: Median imputation + `StandardScaler` for numerical features; mode imputation + `OneHotEncoder` for categorical features.
3. **`SelectFromModel`**: Tree-based feature selection pruning low-importance features.
4. **`GradientBoostingClassifier`**: Evaluated via 5-fold `StratifiedKFold` cross-validation (reporting ROC AUC, F1, and Accuracy mean +/- std) and serialized to `churn_pipeline.joblib`.

## Quick Start
```bash
pip install -r requirements.txt
python train_pipeline.py
python predict.py
```
