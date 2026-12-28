
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    auc,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.dummy import DummyRegressor
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier


# 1. Load dataset

df = pd.read_csv("data/loan_applicants.csv")

df["application_date"] = pd.to_datetime(
    df["application_date"], errors="coerce"
)

df["default"] = df["default"].astype(int)

print("Dataset loaded successfully")
print(df.head())
print("\nDataset shape:", df.shape)

print("\nClass distribution:")
print(df["default"].value_counts())


# 2. Feature engineering

class FeatureCreator(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        X["application_year"] = X["application_date"].dt.year
        X["application_month"] = X["application_date"].dt.month

        X["log_annual_income"] = np.log1p(
            X["annual_income"].clip(lower=0)
        )

        if "loan_amount" in X.columns:
            X["income_to_loan"] = (
                X["annual_income"] / (X["loan_amount"] + 1)
            )

        X = X.drop(columns=["application_date"])

        return X


# 3. Preprocessing pipeline

def create_preprocessor(include_loan_amount=True):

    numeric_columns = [
        "age",
        "annual_income",
        "credit_score",
        "employment_length",
        "application_year",
        "application_month",
        "log_annual_income"
    ]

    if include_loan_amount:
        numeric_columns += [
            "loan_amount",
            "income_to_loan"
        ]

    categorical_columns = [
        "loan_purpose",
        "employment_type"
    ]

    ordinal_columns = [
        "education_level"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
        ("ordinal", ordinal_pipeline, ordinal_columns)
    ])

    return preprocessor


def create_classifier(model):

    return Pipeline([
        ("features", FeatureCreator()),
        ("preprocessor", create_preprocessor(True)),
        ("classifier", model)
    ])


# 4. Split data into train, validation and test

X = df.drop(columns=["default", "loan_amount"])
X["loan_amount"] = df["loan_amount"]

y = df["default"]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nData split completed")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


# 5. Train classification models

models = {

    "Logistic Regression": create_classifier(
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": create_classifier(
        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )
    ),

    "Random Forest": create_classifier(
        RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        )
    ),

    "XGBoost": create_classifier(
        XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            eval_metric="logloss"
        )
    )
}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)


# 6. Evaluate every classifier

results = {}

for name, model in models.items():

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_val, probabilities)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    }

    print("\n------------------------------")
    print(name)
    print("------------------------------")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))


# 7. Results comparison table

results_df = pd.DataFrame(results).T

print("\nCLASSIFICATION RESULTS")
print(results_df.round(4))

results_df.to_csv(
    "classification_results.csv"
)


# 8. Plot ROC curves for three models

roc_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

plt.figure(figsize=(9, 6))

for name in roc_models:

    model = models[name]

    probabilities = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val, probabilities
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()

plt.savefig("roc_curve.png")
plt.show()


# 9. Find the best classification model

best_model_name = max(
    results,
    key=lambda name: results[name]["ROC-AUC"]
)

print("\nBest model before tuning:", best_model_name)


# 10. Decision threshold with at least 75% recall

best_model = models[best_model_name]

best_probabilities = best_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = (
    __import__(
        "sklearn.metrics",
        fromlist=["precision_recall_curve"]
    ).precision_recall_curve(y_val, best_probabilities)
)

valid_indices = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid_indices) > 0:

    best_index = valid_indices[
        np.argmax(precision_values[:-1][valid_indices])
    ]

    selected_threshold = thresholds[best_index]

    selected_precision = precision_values[best_index]

    selected_recall = recall_values[best_index]

    print("\nDecision Threshold Results")

    print("Selected threshold:", round(selected_threshold, 4))
    print("Precision:", round(selected_precision, 4))
    print("Recall:", round(selected_recall, 4))

else:

    selected_threshold = 0.0

    print(
        "\nNo threshold achieved 75% recall. "
        "Further model improvement is needed."
    )


# 11. GridSearchCV for Random Forest

rf_pipeline = create_classifier(
    RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )
)

rf_parameters = {

    "classifier__n_estimators": [100, 200, 300],

    "classifier__max_depth": [5, 8, 12, None],

    "classifier__min_samples_split": [2, 5, 10]

}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

print("\nRandom Forest GridSearchCV")

rf_grid.fit(X_train, y_train)

print("Best Parameters:")
print(rf_grid.best_params_)

print("Best CV Score:")
print(round(rf_grid.best_score_, 4))

tuned_rf = rf_grid.best_estimator_


# 12. RandomizedSearchCV for XGBoost

xgb_pipeline = create_classifier(
    XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    )
)

xgb_parameters = {

    "classifier__n_estimators": [100, 200, 300, 400],

    "classifier__max_depth": [3, 4, 5, 6],

    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],

    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],

    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0]

}

xgb_random = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_parameters,
    n_iter=15,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nXGBoost RandomizedSearchCV")

xgb_random.fit(X_train, y_train)

print("Best Parameters:")
print(xgb_random.best_params_)

print("Best CV Score:")
print(round(xgb_random.best_score_, 4))

tuned_xgb = xgb_random.best_estimator_


# 13. Compare tuned models on validation data

tuned_models = {
    "Tuned Random Forest": tuned_rf,
    "Tuned XGBoost": tuned_xgb
}

for name, model in tuned_models.items():

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    print("\n", name)

    print(
        "Accuracy:",
        round(accuracy_score(y_val, predictions), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_val, predictions, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_val, predictions, zero_division=0), 4)
    )

    print(
        "F1:",
        round(f1_score(y_val, predictions, zero_division=0), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_val, probabilities), 4)
    )


# 14. Select the final best model

final_candidates = {
    **models,
    "Tuned Random Forest": tuned_rf,
    "Tuned XGBoost": tuned_xgb
}

final_scores = {}

for name, model in final_candidates.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    final_scores[name] = roc_auc_score(
        y_val, probabilities
    )

best_model_name = max(
    final_scores,
    key=final_scores.get
)

best_model = final_candidates[best_model_name]

print("\nFINAL BEST MODEL")
print(best_model_name)

print(
    "Validation ROC-AUC:",
    round(final_scores[best_model_name], 4)
)


# 15. Regression model evaluation

regression_X = df.drop(
    columns=["default", "loan_amount"]
)

regression_y = df["loan_amount"]

reg_train_X = regression_X.loc[X_train.index]
reg_val_X = regression_X.loc[X_val.index]
reg_test_X = regression_X.loc[X_test.index]

reg_train_y = regression_y.loc[X_train.index]
reg_val_y = regression_y.loc[X_val.index]


regression_model = Pipeline([

    ("features", FeatureCreator()),

    ("preprocessor", create_preprocessor(False)),

    ("regressor", LinearRegression())

])

regression_model.fit(
    reg_train_X,
    reg_train_y
)

reg_predictions = regression_model.predict(reg_val_X)


# Mean baseline

mean_baseline = DummyRegressor(strategy="mean")

mean_baseline.fit(
    reg_train_X,
    reg_train_y
)

baseline_predictions = mean_baseline.predict(reg_val_X)


# Regression metrics

print("\nREGRESSION MODEL RESULTS")

print(
    "MAE:",
    round(mean_absolute_error(reg_val_y, reg_predictions), 2)
)

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(reg_val_y, reg_predictions)), 2)
)

print(
    "R2 Score:",
    round(r2_score(reg_val_y, reg_predictions), 4)
)


print("\nMEAN BASELINE RESULTS")

print(
    "MAE:",
    round(mean_absolute_error(reg_val_y, baseline_predictions), 2)
)

print(
    "RMSE:",
    round(np.sqrt(mean_squared_error(reg_val_y, baseline_predictions)), 2)
)

print(
    "R2 Score:",
    round(r2_score(reg_val_y, baseline_predictions), 4)
)


# 16. Final test evaluation - only once

print("\nFINAL TEST SET EVALUATION")

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= 0.5
).astype(int)

print("Best Model:", best_model_name)

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Test Precision:",
    round(precision_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Test Recall:",
    round(recall_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Test F1 Score:",
    round(f1_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Test ROC-AUC:",
    round(roc_auc_score(y_test, test_probabilities), 4)
)

print("\nTest Confusion Matrix:")

print(
    confusion_matrix(y_test, test_predictions)
)


print("\nTASK 04 COMPLETED SUCCESSFULLY")


# Recalculate threshold for the final best model

final_probabilities = best_model.predict_proba(X_val)[:, 1]

from sklearn.metrics import precision_recall_curve

p_values, r_values, t_values = precision_recall_curve(
    y_val,
    final_probabilities
)

valid = np.where(r_values[:-1] >= 0.75)[0]

if len(valid) > 0:

    index = valid[np.argmax(p_values[:-1][valid])]

    selected_threshold = t_values[index]

    print("\nFINAL MODEL THRESHOLD")

    print("Threshold:", round(selected_threshold, 4))
    print("Precision:", round(p_values[index], 4))
    print("Recall:", round(r_values[index], 4))

else:
    print("The final model could not achieve 75% recall.")

