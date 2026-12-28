"""Machine Learning model training, comparison, and hyperparameter optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelComparisonResult:
    """Holds trained models, evaluation metrics, and the best selected pipeline."""

    metrics_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Any
    tuned_params: Dict[str, Any]
    test_predictions: pd.DataFrame


def train_and_compare_models(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    train_ratio: float = 0.80,
    optimize_best: bool = True,
    random_state: int = 42,
) -> ModelComparisonResult:
    """Train and compare 4 ML classifiers on time-ordered financial features.

    Models compared:
    1. Logistic Regression (L2 regularized linear baseline)
    2. Random Forest Classifier
    3. HistGradientBoosting Classifier (fast GBDT)
    4. MLP Neural Network Classifier
    """
    df = feat_df.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    unique_dates = np.sort(df["Date"].unique())
    split_idx = int(len(unique_dates) * train_ratio)
    split_date = unique_dates[split_idx]

    train_mask = df["Date"] < split_date
    test_mask = df["Date"] >= split_date

    X_train = df.loc[train_mask, feature_cols].values
    y_train = df.loc[train_mask, "target"].values
    X_test = df.loc[test_mask, feature_cols].values
    y_test = df.loc[test_mask, "target"].values
    fwd_test = df.loc[test_mask, "fwd_return"].values

    candidates: Dict[str, Pipeline] = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=random_state)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        min_samples_leaf=20,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        max_depth=5,
                        learning_rate=0.05,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "MLPNeuralNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=0.01,
                        max_iter=120,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    rows = []
    trained: Dict[str, Pipeline] = {}
    probas: Dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        # Signal-weighted strategy return on test set
        strat_ret = np.where(prob >= 0.52, fwd_test, np.where(prob <= 0.48, -0.25 * fwd_test, 0.0))
        sharpe_proxy = (
            (np.mean(strat_ret) / (np.std(strat_ret) + 1e-9)) * np.sqrt(252 / 5)
        )

        rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "F1_Score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "ROC_AUC": round(float(roc_auc_score(y_test, prob)), 4),
                "Signal_Sharpe": round(float(sharpe_proxy), 3),
            }
        )
        trained[name] = pipe
        probas[name] = prob

    metrics_df = pd.DataFrame(rows).sort_values(
        ["ROC_AUC", "Signal_Sharpe"], ascending=False
    ).reset_index(drop=True)

    best_name = str(metrics_df.iloc[0]["Model"])
    best_pipe = trained[best_name]
    tuned_params: Dict[str, Any] = {}

    # Optional hyperparameter optimization on the winning model via TimeSeriesSplit
    if optimize_best:
        param_grids = {
            "HistGradientBoosting": {
                "clf__learning_rate": [0.03, 0.07],
                "clf__max_depth": [4, 6],
            },
            "RandomForest": {
                "clf__max_depth": [6, 10],
                "clf__min_samples_leaf": [15, 30],
            },
            "LogisticRegression": {
                "clf__C": [0.1, 0.5, 2.0],
            },
            "MLPNeuralNet": {
                "clf__alpha": [0.005, 0.05],
            },
        }
        grid = param_grids.get(best_name)
        if grid:
            tscv = TimeSeriesSplit(n_splits=3)
            search = GridSearchCV(
                candidates[best_name],
                param_grid=grid,
                cv=tscv,
                scoring="roc_auc",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            tuned_params = search.best_params_

            # Re-evaluate tuned model on test set
            tuned_prob = best_pipe.predict_proba(X_test)[:, 1]
            tuned_pred = (tuned_prob >= 0.5).astype(int)
            probas[best_name] = tuned_prob
            metrics_df.loc[metrics_df["Model"] == best_name, "Accuracy"] = round(
                float(accuracy_score(y_test, tuned_pred)), 4
            )
            metrics_df.loc[metrics_df["Model"] == best_name, "ROC_AUC"] = round(
                float(roc_auc_score(y_test, tuned_prob)), 4
            )

    test_df = df.loc[test_mask, ["Date", "Ticker", "Close", "fwd_return", "target"]].copy()
    test_df["pred_prob"] = probas[best_name]
    test_df["pred_signal"] = np.where(
        test_df["pred_prob"] >= 0.55,
        "BUY",
        np.where(test_df["pred_prob"] <= 0.45, "SELL", "HOLD"),
    )

    return ModelComparisonResult(
        metrics_df=metrics_df,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        tuned_params=tuned_params,
        test_predictions=test_df.reset_index(drop=True),
    )
