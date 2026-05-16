"""Train exact-score expected-goals regressors."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from app.core.database import SessionLocal, create_db_and_tables
from app.ml.features import FEATURE_SETS, build_training_rows, rows_to_matrix
from app.ml.model_store import load_score_model, save_candidate_score_model, save_score_model
from app.ml.poisson import score_outcome, score_probability_matrix
from app.ml.train import TRAINING_DEVICES, chronological_split, resolve_training_device, sample_weights

RHO_OPTIONS = (-0.14, -0.10, -0.08, -0.05, 0.0)
LABELS = ("H", "D", "A")


@dataclass(frozen=True)
class ScoreVariant:
    variant_id: str
    model_name: str
    feature_set: str
    half_life_days: int | None
    rho: float
    payload: dict[str, Any]
    validation_metrics: dict[str, object]
    test_metrics: dict[str, object]


def fit_regressor(estimator: object, x_train: np.ndarray, y_train: np.ndarray, weights: np.ndarray | None) -> object:
    if weights is not None:
        estimator.fit(x_train, y_train, sample_weight=weights)
    else:
        estimator.fit(x_train, y_train)
    return estimator


def clamp_predictions(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.05, 5.0)


def actual_outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if away_goals > home_goals:
        return "A"
    return "D"


def evaluate_score_predictions(
    y_home: np.ndarray,
    y_away: np.ndarray,
    pred_home: np.ndarray,
    pred_away: np.ndarray,
    rho: float,
) -> dict[str, object]:
    pred_home = clamp_predictions(pred_home)
    pred_away = clamp_predictions(pred_away)
    home_errors = pred_home - y_home
    away_errors = pred_away - y_away
    absolute_errors = np.concatenate([np.abs(home_errors), np.abs(away_errors)])
    squared_errors = np.concatenate([home_errors**2, away_errors**2])
    exact_hits = []
    top3_hits = []
    top5_hits = []
    brier_rows = []
    for actual_home, actual_away, home_xg, away_xg in zip(y_home, y_away, pred_home, pred_away, strict=False):
        actual_home_int = int(actual_home)
        actual_away_int = int(actual_away)
        scores = sorted(score_probability_matrix(home_xg, away_xg, rho=rho), key=lambda item: item.probability, reverse=True)
        exact_score = (actual_home_int, actual_away_int)
        exact_hits.append((scores[0].home_goals, scores[0].away_goals) == exact_score)
        top3_hits.append(any((score.home_goals, score.away_goals) == exact_score for score in scores[:3]))
        top5_hits.append(any((score.home_goals, score.away_goals) == exact_score for score in scores[:5]))
        actual = actual_outcome(actual_home_int, actual_away_int)
        totals = {"H": 0.0, "D": 0.0, "A": 0.0}
        for score in scores:
            totals[score_outcome(score)] += score.probability
        probs = {label: totals[label] for label in LABELS}
        brier_rows.append(sum((probs[label] - float(label == actual)) ** 2 for label in LABELS))
    return {
        "home_mae": float(np.mean(np.abs(home_errors))),
        "away_mae": float(np.mean(np.abs(away_errors))),
        "overall_mae": float(np.mean(absolute_errors)),
        "home_rmse": float(math.sqrt(np.mean(home_errors**2))),
        "away_rmse": float(math.sqrt(np.mean(away_errors**2))),
        "overall_rmse": float(math.sqrt(np.mean(squared_errors))),
        "exact_score_accuracy": float(np.mean(exact_hits)),
        "top3_score_hit_rate": float(np.mean(top3_hits)),
        "top5_score_hit_rate": float(np.mean(top5_hits)),
        "outcome_brier_score": float(np.mean(brier_rows)),
        "rho": float(rho),
    }


def model_factories(training_device: str = "auto", gpu_only: bool = False) -> list[tuple[str, object]]:
    resolved_device = resolve_training_device(training_device)
    factories: list[tuple[str, object]] = []
    try:
        from xgboost import XGBRegressor  # type: ignore

        factories.append(
            (
                f"XGBRegressor({resolved_device})",
                XGBRegressor(
                    objective="count:poisson",
                    eval_metric="rmse",
                    tree_method="hist",
                    device=resolved_device,
                    n_estimators=520,
                    learning_rate=0.035,
                    max_depth=6,
                    subsample=0.95,
                    colsample_bytree=0.95,
                    random_state=42,
                    n_jobs=-1,
                ),
            )
        )
    except ImportError:
        if gpu_only:
            raise

    if gpu_only:
        return factories

    return [
        (
            "HistGradientBoostingPoisson",
            HistGradientBoostingRegressor(
                loss="poisson",
                learning_rate=0.06,
                max_iter=180,
                l2_regularization=0.05,
                random_state=42,
            ),
        ),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=220,
                min_samples_leaf=8,
                max_depth=18,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        *factories,
    ]


def feature_set_options() -> list[str]:
    return ["current_plus_clubelo", "current_plus_draw", "all_features"]


def selection_score(metrics: dict[str, object]) -> tuple[float, float, float]:
    return (
        float(metrics["overall_rmse"]),
        float(metrics["outcome_brier_score"]),
        -float(metrics["top5_score_hit_rate"]),
    )


def build_variants(
    rows: list[dict[str, Any]],
    split,
    half_life_days: int | None,
    training_device: str = "auto",
    gpu_only: bool = False,
) -> list[ScoreVariant]:
    y_home = np.asarray([float(row["home_goals"]) for row in rows], dtype=float)
    y_away = np.asarray([float(row["away_goals"]) for row in rows], dtype=float)
    weights = sample_weights(rows, split.train, half_life_days) if half_life_days else None
    variants: list[ScoreVariant] = []
    for feature_set in feature_set_options():
        columns = FEATURE_SETS[feature_set]
        x_values = rows_to_matrix(rows, columns)
        for model_name, estimator in model_factories(training_device, gpu_only=gpu_only):
            home_model = fit_regressor(clone(estimator), x_values[split.train], y_home[split.train], weights)
            away_model = fit_regressor(clone(estimator), x_values[split.train], y_away[split.train], weights)
            validation_home = clamp_predictions(home_model.predict(x_values[split.validation]))
            validation_away = clamp_predictions(away_model.predict(x_values[split.validation]))
            test_home = clamp_predictions(home_model.predict(x_values[split.test]))
            test_away = clamp_predictions(away_model.predict(x_values[split.test]))
            best_rho = min(
                RHO_OPTIONS,
                key=lambda rho: selection_score(
                    evaluate_score_predictions(
                        y_home[split.validation],
                        y_away[split.validation],
                        validation_home,
                        validation_away,
                        rho,
                    )
                ),
            )
            validation_metrics = {
                "variant_id": f"{feature_set}:{model_name}:{half_life_days}:{best_rho}",
                "model_name": model_name,
                "feature_set": feature_set,
                "half_life_days": half_life_days,
                "split": "validation",
                **evaluate_score_predictions(
                    y_home[split.validation],
                    y_away[split.validation],
                    validation_home,
                    validation_away,
                    best_rho,
                ),
            }
            test_metrics = {
                **{key: value for key, value in validation_metrics.items() if key != "split"},
                "split": "test",
                **evaluate_score_predictions(
                    y_home[split.test],
                    y_away[split.test],
                    test_home,
                    test_away,
                    best_rho,
                ),
            }
            payload = {
                "home_goal_model": home_model,
                "away_goal_model": away_model,
                "feature_columns": columns,
                "rho": best_rho,
                "max_goals": 8,
                "model_name": model_name,
                "score_method": "score_regression_poisson_dixon_coles",
            }
            variants.append(
                ScoreVariant(
                    variant_id=str(validation_metrics["variant_id"]),
                    model_name=model_name,
                    feature_set=feature_set,
                    half_life_days=half_life_days,
                    rho=best_rho,
                    payload=payload,
                    validation_metrics=validation_metrics,
                    test_metrics=test_metrics,
                )
            )
    return variants


def should_deploy_score_model(selected_metrics: dict[str, object], force_deploy: bool = False) -> tuple[bool, dict[str, object] | None]:
    if force_deploy:
        return True, None
    deployed = load_score_model()
    if not deployed or not deployed.get("metrics"):
        return True, None
    deployed_metrics = deployed["metrics"]
    return selection_score(selected_metrics) <= selection_score(deployed_metrics), deployed_metrics


def train_score_model(
    dataset_name: str = "football-data-score",
    half_life_days: int = 365,
    force_deploy: bool = False,
    training_device: str = "auto",
    gpu_only: bool = False,
) -> dict[str, object]:
    create_db_and_tables()
    with SessionLocal() as db:
        _, _, rows = build_training_rows(db)
    if len(rows) < 30:
        raise ValueError("At least 30 imported matches are required before score training.")
    split = chronological_split(rows)
    if len(split.validation) == 0 or len(split.test) == 0:
        raise ValueError("Not enough chronological rows for validation and test splits.")
    resolved_device = resolve_training_device(training_device)
    variants = build_variants(rows, split, half_life_days, training_device=training_device, gpu_only=gpu_only)
    if not variants:
        raise ValueError("No score model variants were produced.")
    selected = min(variants, key=lambda variant: selection_score(variant.validation_metrics))
    selected_payload = dict(selected.payload)
    selected_payload.update(
        {
            "dataset_name": dataset_name,
            "metrics": selected.test_metrics,
            "validation_metrics": selected.validation_metrics,
            "split_summary": split.summary,
            "training_device": resolved_device,
            "gpu_only": gpu_only,
            "variant_metrics": {
                "validation": [variant.validation_metrics for variant in variants],
                "test": [variant.test_metrics for variant in variants],
            },
        }
    )
    deploy, previous_metrics = should_deploy_score_model(selected.test_metrics, force_deploy=force_deploy)
    artifact_path = save_score_model(selected_payload) if deploy else save_candidate_score_model(selected_payload)
    return {
        "artifact_path": str(artifact_path),
        "deployed": deploy,
        "previous_deployed_metrics": previous_metrics,
        "training_device": resolved_device,
        "gpu_only": gpu_only,
        "selected_model_type": selected.model_name,
        "selected_variant_family": selected.feature_set,
        "selected_half_life_days": selected.half_life_days,
        "split_summary": split.summary,
        **selected.test_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train expected-goals regressors for exact score prediction.")
    parser.add_argument("--dataset-name", default="football-data-score")
    parser.add_argument("--half-life-days", type=int, default=365, choices=[180, 365, 730])
    parser.add_argument("--force-deploy", action="store_true")
    parser.add_argument("--device", default="auto", choices=TRAINING_DEVICES, help="Training device for optional GPU estimators.")
    parser.add_argument("--gpu-only", action="store_true", help="Train only CUDA-capable estimators.")
    args = parser.parse_args()
    result = train_score_model(
        args.dataset_name,
        args.half_life_days,
        force_deploy=args.force_deploy,
        training_device=args.device,
        gpu_only=args.gpu_only,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
