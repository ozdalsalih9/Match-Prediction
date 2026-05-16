"""Train time-aware match result classifiers and select deployable artifacts."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from sqlalchemy import select
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from app.core.database import SessionLocal, create_db_and_tables
from app.core.config import settings
from app.injuries.api_football import refresh_api_football_injuries
from app.ml.calibration import SigmoidMulticlassCalibrator
from app.ml.evaluate import evaluate_classifier
from app.ml.features import FEATURE_SETS, build_training_rows, rows_to_matrix
from app.ml.model_store import load_model, save_candidate_model, save_model
from app.models.match import Match
from app.models.model_run import ModelRun

LABELS = ["H", "D", "A"]
HALF_LIFE_OPTIONS: tuple[int | None, ...] = (None, 180, 365, 730)
DRAW_MIN_PROB_OPTIONS = (0.28, 0.30, 0.32, 0.34, 0.36)
HOME_AWAY_DIFF_OPTIONS = (0.06, 0.08, 0.10, 0.12, 0.15)
DEPLOYMENT_MODES = ("best_probability_model", "best_accuracy_model", "best_macro_f1_model", "best_draw_balanced_model")
TRAINING_DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    summary: dict[str, object]


@dataclass
class ProbabilityVariant:
    variant_id: str
    variant_name: str
    model_name: str
    feature_set: str
    half_life_days: int | None
    class_weighting: str
    model_family: str
    payload: dict[str, Any]
    validation_probabilities: np.ndarray
    test_probabilities: np.ndarray
    validation_metrics: dict[str, object]
    test_metrics: dict[str, object]


class EncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        device: str = "cpu",
        n_estimators: int = 450,
        learning_rate: float = 0.035,
        max_depth: int = 5,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        random_state: int = 42,
    ) -> None:
        self.device = device
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, x_values: np.ndarray, y_values: np.ndarray, sample_weight: np.ndarray | None = None) -> "EncodedXGBClassifier":
        from xgboost import XGBClassifier  # type: ignore

        self.encoder_ = LabelEncoder()
        encoded_y = self.encoder_.fit_transform(y_values)
        self.classes_ = self.encoder_.classes_
        self.model_ = XGBClassifier(
            objective="multi:softprob",
            num_class=len(self.classes_),
            eval_metric="mlogloss",
            tree_method="hist",
            device=self.device,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(x_values, encoded_y, sample_weight=sample_weight)
        return self

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(x_values)


EncodedXGBClassifier.__module__ = "app.ml.train"


def cuda_available() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    try:
        subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=5)
        return True
    except (subprocess.SubprocessError, OSError):
        return False


def resolve_training_device(training_device: str) -> str:
    if training_device in {"auto", "cuda"} and cuda_available():
        return "cuda"
    return "cpu"


def season_sort_key(rows: list[dict[str, object]], season: str) -> date:
    season_dates = [row["match_date"] for row in rows if row["season"] == season]
    return min(season_dates) if season_dates else date.min


def chronological_split(rows: list[dict[str, object]]) -> SplitIndices:
    seasons = sorted({str(row["season"]) for row in rows}, key=lambda season: season_sort_key(rows, season))
    if len(seasons) >= 3:
        test_season = seasons[-1]
        validation_season = seasons[-2]
        train_seasons = set(seasons[:-2])
        train = np.asarray([index for index, row in enumerate(rows) if row["season"] in train_seasons], dtype=int)
        validation = np.asarray([index for index, row in enumerate(rows) if row["season"] == validation_season], dtype=int)
        test = np.asarray([index for index, row in enumerate(rows) if row["season"] == test_season], dtype=int)
        return SplitIndices(
            train=train,
            validation=validation,
            test=test,
            summary={
                "strategy": "walk_forward_last_two_seasons",
                "train_seasons": sorted(train_seasons),
                "validation_season": validation_season,
                "test_season": test_season,
            },
        )

    total = len(rows)
    train_end = max(int(total * 0.7), 1)
    validation_end = max(int(total * 0.85), train_end + 1)
    return SplitIndices(
        train=np.arange(0, train_end),
        validation=np.arange(train_end, min(validation_end, total)),
        test=np.arange(min(validation_end, total), total),
        summary={
            "strategy": "chronological_ratio_fallback",
            "train_rows": train_end,
            "validation_rows": max(min(validation_end, total) - train_end, 0),
            "test_rows": max(total - min(validation_end, total), 0),
        },
    )


def sample_weights(rows: list[dict[str, object]], indices: np.ndarray, half_life_days: int | None) -> np.ndarray | None:
    if half_life_days is None:
        return None
    indexed_dates = [rows[index]["match_date"] for index in indices]
    reference_date = max(indexed_dates)
    return np.asarray(
        [
            math.exp(-math.log(2.0) * max((reference_date - rows[index]["match_date"]).days, 0) / half_life_days)
            for index in indices
        ],
        dtype=float,
    )


def fit_estimator(estimator: object, x_train: np.ndarray, y_train: np.ndarray, weights: np.ndarray | None) -> object:
    if isinstance(estimator, Pipeline):
        fit_kwargs = {"classifier__sample_weight": weights} if weights is not None else {}
        estimator.fit(x_train, y_train, **fit_kwargs)
    elif weights is not None:
        estimator.fit(x_train, y_train, sample_weight=weights)
    else:
        estimator.fit(x_train, y_train)
    return estimator


def aligned_probabilities(estimator: object, x_values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    raw_probabilities = estimator.predict_proba(x_values)
    aligned_rows: list[list[float]] = []
    for row in raw_probabilities:
        proba_map = dict(zip(estimator.classes_, row, strict=False))
        aligned_rows.append([float(proba_map.get(label, 0.0)) for label in LABELS])
    aligned = np.asarray(aligned_rows, dtype=float)
    row_sums = aligned.sum(axis=1)
    row_sums[row_sums == 0.0] = 1.0
    return aligned / row_sums[:, None], LABELS


def argmax_predictions(probabilities: np.ndarray, labels: list[str]) -> np.ndarray:
    return np.asarray(labels)[np.argmax(probabilities, axis=1)]


def draw_rule_predictions(
    probabilities: np.ndarray,
    labels: list[str],
    draw_min_prob: float,
    home_away_prob_diff_threshold: float,
) -> np.ndarray:
    predictions = argmax_predictions(probabilities, labels)
    home_index = labels.index("H")
    draw_index = labels.index("D")
    away_index = labels.index("A")
    draw_mask = (
        (np.abs(probabilities[:, home_index] - probabilities[:, away_index]) < home_away_prob_diff_threshold)
        & (probabilities[:, draw_index] > draw_min_prob)
    )
    predictions[draw_mask] = "D"
    return predictions


def tune_draw_decision_rule(
    y_validation: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    best_non_threshold_accuracy: float,
) -> dict[str, object]:
    candidates: list[dict[str, object]] = []
    for draw_min_prob in DRAW_MIN_PROB_OPTIONS:
        for difference_threshold in HOME_AWAY_DIFF_OPTIONS:
            predictions = draw_rule_predictions(probabilities, labels, draw_min_prob, difference_threshold)
            metrics = evaluate_classifier(y_validation, probabilities, predictions, labels)
            if float(metrics["accuracy"]) < best_non_threshold_accuracy - 0.015:
                continue
            candidates.append(
                {
                    "draw_min_prob": draw_min_prob,
                    "home_away_prob_diff_threshold": difference_threshold,
                    **metrics,
                }
            )
    if not candidates:
        return {"draw_min_prob": None, "home_away_prob_diff_threshold": None, "constraints_satisfied": False}

    constrained = [
        item for item in candidates if float(item["draw_precision"]) >= 0.30 and float(item["draw_recall"]) >= 0.25
    ]
    pool = constrained or candidates
    best = max(
        pool,
        key=lambda item: (
            float(item["macro_f1"]),
            float(item["draw_f1"]),
            float(item["accuracy"]),
        ),
    )
    return {
        "draw_min_prob": float(best["draw_min_prob"]),
        "home_away_prob_diff_threshold": float(best["home_away_prob_diff_threshold"]),
        "constraints_satisfied": bool(constrained),
        "validation_metrics": best,
    }


def decay_options(half_life_days: int, compare_all_decays: bool) -> tuple[int | None, ...]:
    return HALF_LIFE_OPTIONS if compare_all_decays else (None, half_life_days)


def model_factories(training_device: str = "auto", gpu_only: bool = False) -> list[tuple[str, object, str]]:
    resolved_device = resolve_training_device(training_device)
    factories: list[tuple[str, object, str]] = []

    try:
        import xgboost  # noqa: F401

        factories.append(
            (
                f"XGBoost({resolved_device})",
                EncodedXGBClassifier(device=resolved_device),
                "none",
            )
        )
    except ImportError:
        if gpu_only:
            raise

    if gpu_only:
        return factories

    factories = [
        ("DummyClassifier", DummyClassifier(strategy="prior"), "none"),
        (
            "LogisticRegression",
            Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1000))]),
            "none",
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, l2_regularization=0.1, random_state=42),
            "none",
        ),
        *factories,
    ]

    factories.append(
        (
            "RandomForestDefault",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
            "none",
        )
    )
    for n_estimators in (200, 400):
        for max_depth in (None, 10):
            for min_samples_leaf in (5, 10, 20):
                for class_weight_name, class_weight in (("none", None), ("mild_draw_1.15", {"H": 1.0, "D": 1.15, "A": 1.0})):
                    factories.append(
                        (
                            f"RandomForestTuned(n={n_estimators},depth={max_depth},leaf={min_samples_leaf})",
                            RandomForestClassifier(
                                n_estimators=n_estimators,
                                max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                class_weight=class_weight,
                                random_state=42,
                                n_jobs=-1,
                            ),
                            class_weight_name,
                        )
                    )

    try:
        from lightgbm import LGBMClassifier  # type: ignore

        factories.append(
            (
                f"LightGBM({resolved_device})",
                LGBMClassifier(
                    n_estimators=500,
                    learning_rate=0.03,
                    num_leaves=31,
                    objective="multiclass",
                    device="gpu" if resolved_device == "cuda" else "cpu",
                    random_state=42,
                    verbose=-1,
                ),
                "none",
            )
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier  # type: ignore

        factories.append(
            (
                f"CatBoost({resolved_device})",
                CatBoostClassifier(
                    iterations=400,
                    learning_rate=0.03,
                    depth=6,
                    loss_function="MultiClass",
                    task_type="GPU" if resolved_device == "cuda" else "CPU",
                    verbose=False,
                    random_seed=42,
                ),
                "none",
            )
        )
    except ImportError:
        pass

    return factories


def probability_sort_key(record: dict[str, object]) -> tuple[float, float, float]:
    return (
        float(record.get("rps", 99.0)),
        float(record.get("brier_score", 99.0)),
        float(record.get("log_loss", 99.0)),
    )


def higher_is_better(metric: str) -> bool:
    return metric in {"accuracy", "macro_f1", "weighted_f1", "draw_f1", "draw_recall"}


def compare_records(candidate: dict[str, object], current: dict[str, object] | None, metric: str) -> bool:
    if current is None:
        return True
    if metric == "probability":
        return probability_sort_key(candidate) < probability_sort_key(current)
    if higher_is_better(metric):
        return float(candidate[metric]) > float(current[metric])
    return float(candidate[metric]) < float(current[metric])


def comparison_row(record: dict[str, object]) -> dict[str, object]:
    return {
        "variant_name": record.get("variant_name"),
        "model_name": record.get("model_name"),
        "accuracy": record.get("accuracy"),
        "macro_f1": record.get("macro_f1"),
        "weighted_f1": record.get("weighted_f1"),
        "draw_precision": record.get("draw_precision"),
        "draw_recall": record.get("draw_recall"),
        "draw_f1": record.get("draw_f1"),
        "brier_score": record.get("brier_score"),
        "log_loss": record.get("log_loss"),
        "rps": record.get("rps"),
        "predicted_class_distribution": record.get("predicted_class_distribution"),
        "true_class_distribution": record.get("true_class_distribution"),
    }


def baseline_records(y_train: np.ndarray, y_eval: np.ndarray, split_name: str) -> list[dict[str, object]]:
    prior = np.asarray([np.mean(y_train == label) for label in LABELS], dtype=float)
    prior = prior / (prior.sum() or 1.0)
    baselines: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("always_home_win", np.tile(np.asarray([1.0, 0.0, 0.0]), (len(y_eval), 1)), np.full(len(y_eval), "H")),
        ("class_prior_probability", np.tile(prior, (len(y_eval), 1)), np.full(len(y_eval), LABELS[int(np.argmax(prior))])),
    ]
    output = []
    for name, probabilities, predictions in baselines:
        output.append(
            {
                "variant_id": f"baseline:{name}:{split_name}",
                "variant_name": name,
                "model_name": name,
                "split": split_name,
                "decision_rule": "baseline",
                **evaluate_classifier(y_eval, probabilities, predictions, LABELS),
            }
        )
    return output


def build_probability_variants(
    rows: list[dict[str, Any]],
    y: np.ndarray,
    split: SplitIndices,
    half_life_days: int,
    compare_all_decays: bool,
    allow_dummy_selection: bool,
    training_device: str = "auto",
    gpu_only: bool = False,
) -> list[ProbabilityVariant]:
    matrices = {name: (rows_to_matrix(rows, columns), columns) for name, columns in FEATURE_SETS.items()}
    variants: list[ProbabilityVariant] = []
    for model_name, estimator, class_weighting in model_factories(training_device, gpu_only=gpu_only):
        if model_name == "DummyClassifier" and not allow_dummy_selection:
            continue
        for candidate_half_life in decay_options(half_life_days, compare_all_decays):
            weights = sample_weights(rows, split.train, candidate_half_life)
            for feature_set, (x_values, columns) in matrices.items():
                if model_name.startswith(("LightGBM", "CatBoost", "XGBoost")) and feature_set != "all_features":
                    continue
                if model_name.startswith("RandomForestTuned") and feature_set != "all_features":
                    continue
                fitted = fit_estimator(clone(estimator), x_values[split.train], y[split.train], weights)
                validation_probabilities, labels = aligned_probabilities(fitted, x_values[split.validation])
                test_probabilities, _ = aligned_probabilities(fitted, x_values[split.test])
                validation_predictions = argmax_predictions(validation_probabilities, labels)
                test_predictions = argmax_predictions(test_probabilities, labels)
                variant_id = f"{feature_set}:{model_name}:{candidate_half_life}:{class_weighting}:argmax"
                validation_metrics = {
                    "variant_id": variant_id,
                    "variant_name": feature_set,
                    "model_name": model_name,
                    "model_type": model_name,
                    "feature_set": feature_set,
                    "half_life_days": candidate_half_life,
                    "class_weighting": class_weighting,
                    "split": "validation",
                    "decision_rule": "argmax",
                    "probability_calibration": "none",
                    **evaluate_classifier(y[split.validation], validation_probabilities, validation_predictions, labels),
                }
                test_metrics = {
                    **{key: value for key, value in validation_metrics.items() if key not in {"split"}},
                    "split": "test",
                    **evaluate_classifier(y[split.test], test_probabilities, test_predictions, labels),
                }
                payload = {
                    "model_family": "multiclass",
                    "model": fitted,
                    "labels": labels,
                    "feature_columns": columns,
                    "probability_calibrator": None,
                    "draw_decision_rule": None,
                }
                variants.append(
                    ProbabilityVariant(
                        variant_id=variant_id,
                        variant_name=feature_set,
                        model_name=model_name,
                        feature_set=feature_set,
                        half_life_days=candidate_half_life,
                        class_weighting=class_weighting,
                        model_family="multiclass",
                        payload=payload,
                        validation_probabilities=validation_probabilities,
                        test_probabilities=test_probabilities,
                        validation_metrics=validation_metrics,
                        test_metrics=test_metrics,
                    )
                )

                if model_name.startswith("LogisticRegression"):
                    calibrator = SigmoidMulticlassCalibrator.fit(y[split.validation], validation_probabilities, labels)
                    calibrated_validation = calibrator.transform(validation_probabilities)
                    calibrated_test = calibrator.transform(test_probabilities)
                    calibrated_id = f"{feature_set}:{model_name}:{candidate_half_life}:{class_weighting}:sigmoid"
                    calibrated_validation_metrics = {
                        **{key: value for key, value in validation_metrics.items() if key not in {"variant_id", "probability_calibration"}},
                        "variant_id": calibrated_id,
                        "model_name": f"{model_name}+sigmoid",
                        "model_type": f"{model_name}+sigmoid",
                        "probability_calibration": "sigmoid",
                        "uncalibrated_brier_score": validation_metrics["brier_score"],
                        "uncalibrated_log_loss": validation_metrics["log_loss"],
                        **evaluate_classifier(
                            y[split.validation],
                            calibrated_validation,
                            argmax_predictions(calibrated_validation, labels),
                            labels,
                        ),
                    }
                    calibrated_test_metrics = {
                        **{key: value for key, value in calibrated_validation_metrics.items() if key not in {"split"}},
                        "split": "test",
                        "model_name": f"{model_name}+sigmoid",
                        "model_type": f"{model_name}+sigmoid",
                        "uncalibrated_brier_score": test_metrics["brier_score"],
                        "uncalibrated_log_loss": test_metrics["log_loss"],
                        **evaluate_classifier(y[split.test], calibrated_test, argmax_predictions(calibrated_test, labels), labels),
                    }
                    for record in (calibrated_validation_metrics, calibrated_test_metrics):
                        record["calibration_brier_delta"] = float(record["brier_score"]) - float(record["uncalibrated_brier_score"])
                        record["calibration_log_loss_delta"] = float(record["log_loss"]) - float(record["uncalibrated_log_loss"])
                        record["calibration_worse"] = bool(record["calibration_brier_delta"] > 0 or record["calibration_log_loss_delta"] > 0)
                    calibrated_payload = {
                        "model_family": "multiclass",
                        "model": fitted,
                        "labels": labels,
                        "feature_columns": columns,
                        "probability_calibrator": calibrator,
                        "draw_decision_rule": None,
                    }
                    variants.append(
                        ProbabilityVariant(
                            variant_id=calibrated_id,
                            variant_name=feature_set,
                            model_name=f"{model_name}+sigmoid",
                            feature_set=feature_set,
                            half_life_days=candidate_half_life,
                            class_weighting=class_weighting,
                            model_family="multiclass",
                            payload=calibrated_payload,
                            validation_probabilities=calibrated_validation,
                            test_probabilities=calibrated_test,
                            validation_metrics=calibrated_validation_metrics,
                            test_metrics=calibrated_test_metrics,
                        )
                    )
    return variants


def attach_threshold_record(
    variant: ProbabilityVariant,
    threshold: dict[str, object],
    y_test: np.ndarray,
) -> tuple[dict[str, object], dict[str, Any]]:
    payload = dict(variant.payload)
    if threshold.get("draw_min_prob") is None:
        test_predictions = argmax_predictions(variant.test_probabilities, LABELS)
        payload["draw_decision_rule"] = None
        threshold_values: dict[str, object] = {
            "draw_min_prob": None,
            "home_away_prob_diff_threshold": None,
            "threshold_constraints_satisfied": False,
        }
    else:
        threshold_values = {
            "draw_min_prob": threshold["draw_min_prob"],
            "home_away_prob_diff_threshold": threshold["home_away_prob_diff_threshold"],
            "threshold_constraints_satisfied": threshold["constraints_satisfied"],
        }
        payload["draw_decision_rule"] = {
            "draw_min_prob": threshold["draw_min_prob"],
            "home_away_prob_diff_threshold": threshold["home_away_prob_diff_threshold"],
        }
        test_predictions = draw_rule_predictions(
            variant.test_probabilities,
            LABELS,
            float(threshold["draw_min_prob"]),
            float(threshold["home_away_prob_diff_threshold"]),
        )
    record = {
        **variant.test_metrics,
        **threshold_values,
        "decision_rule": "strict_draw_threshold" if threshold_values["draw_min_prob"] is not None else "argmax",
        **evaluate_classifier(y_test, variant.test_probabilities, test_predictions, LABELS),
    }
    return record, payload


def select_variant(
    variants: list[ProbabilityVariant],
    deployment_mode: str,
    y_validation: np.ndarray,
    y_test: np.ndarray,
) -> tuple[ProbabilityVariant, dict[str, object], dict[str, Any], list[dict[str, object]]]:
    non_threshold_best_accuracy = max(float(item.validation_metrics["accuracy"]) for item in variants)
    decision_records: list[dict[str, object]] = []
    payloads_by_variant: dict[str, dict[str, Any]] = {}

    for variant in variants:
        threshold = tune_draw_decision_rule(y_validation, variant.validation_probabilities, LABELS, non_threshold_best_accuracy)
        threshold_record, threshold_payload = attach_threshold_record(variant, threshold, y_test)
        argmax_record = {**variant.test_metrics, "decision_rule": "argmax"}
        decision_records.extend([argmax_record, threshold_record])
        payloads_by_variant[str(argmax_record["variant_id"]) + ":argmax"] = variant.payload
        payloads_by_variant[str(threshold_record["variant_id"]) + ":threshold"] = threshold_payload

    if deployment_mode == "best_probability_model":
        probability_variant = min(variants, key=lambda item: probability_sort_key(item.validation_metrics))
        selected_record = next(
            record for record in decision_records if record["variant_id"] == probability_variant.variant_id and record["decision_rule"] == "argmax"
        )
        selected_payload = probability_variant.payload
        return probability_variant, selected_record, selected_payload, decision_records

    if deployment_mode == "best_accuracy_model":
        selected_record = max(decision_records, key=lambda item: (float(item["accuracy"]), float(item["macro_f1"])))
    elif deployment_mode == "best_macro_f1_model":
        selected_record = max(decision_records, key=lambda item: (float(item["macro_f1"]), float(item["accuracy"])))
    else:
        selected_record = max(
            decision_records,
            key=lambda item: (
                float(item["draw_f1"]),
                float(item["draw_precision"] >= 0.30),
                float(item["draw_recall"] >= 0.25),
                float(item["macro_f1"]),
                float(item["accuracy"]),
            ),
        )
    selected_variant = next(item for item in variants if item.variant_id == selected_record["variant_id"])
    payload_key = f"{selected_record['variant_id']}:{'threshold' if selected_record['decision_rule'] != 'argmax' else 'argmax'}"
    return selected_variant, selected_record, payloads_by_variant[payload_key], decision_records


def deployed_model_beaten(selected_metrics: dict[str, object], deployment_mode: str) -> tuple[bool, dict[str, object] | None]:
    deployed = load_model()
    if not deployed or not deployed.get("metrics"):
        return True, None
    deployed_metrics = deployed["metrics"]
    criterion = {
        "best_probability_model": "probability",
        "best_accuracy_model": "accuracy",
        "best_macro_f1_model": "macro_f1",
        "best_draw_balanced_model": "draw_f1",
    }[deployment_mode]
    return compare_records(selected_metrics, deployed_metrics, criterion), deployed_metrics


def train_model(
    dataset_name: str,
    half_life_days: int = 365,
    compare_all_decays: bool = True,
    deployment_mode: str = "best_probability_model",
    allow_dummy_selection: bool = False,
    force_deploy: bool = False,
    training_device: str = "auto",
    gpu_only: bool = False,
) -> dict[str, object]:
    create_db_and_tables()
    with SessionLocal() as db:
        if settings.enable_api_football_injury_refresh_on_train and settings.api_football_api_key:
            injury_dates = list(
                db.scalars(
                    select(Match.date)
                    .distinct()
                    .order_by(Match.date.desc())
                    .limit(settings.api_football_max_training_injury_requests)
                )
            )
            refresh_api_football_injuries(
                db,
                injury_dates,
                max_requests=settings.api_football_max_training_injury_requests,
            )
        _, y, rows = build_training_rows(db)
        if len(y) < 30:
            raise ValueError("At least 30 imported matches are recommended before training.")
        if len(set(y.tolist())) < 3:
            raise ValueError("Training data must contain home wins, draws, and away wins.")
        split = chronological_split(rows)
        if len(split.validation) == 0 or len(split.test) == 0:
            raise ValueError("Not enough chronological rows for validation and test splits.")

        resolved_device = resolve_training_device(training_device)
        variants = build_probability_variants(
            rows,
            y,
            split,
            half_life_days,
            compare_all_decays,
            allow_dummy_selection,
            training_device=training_device,
            gpu_only=gpu_only,
        )
        if not variants:
            raise ValueError("No selectable model variants were produced.")

        selected_variant, selected_metrics, selected_payload, decision_records = select_variant(
            variants,
            deployment_mode,
            y[split.validation],
            y[split.test],
        )
        validation_variants = [variant.validation_metrics for variant in variants]
        probability_test_variants = [variant.test_metrics for variant in variants]
        baseline_metrics = baseline_records(y[split.train], y[split.test], "test")
        comparison_table = [
            comparison_row(record)
            for record in sorted(
                probability_test_variants + decision_records + baseline_metrics,
                key=lambda item: (float(item.get("rps", 99.0)), -float(item.get("macro_f1", 0.0))),
            )
        ]

        should_deploy, previous_metrics = deployed_model_beaten(selected_metrics, deployment_mode)
        deployed = force_deploy or should_deploy
        selected_payload.update(
            {
                "metrics": selected_metrics,
                "validation_metrics": selected_variant.validation_metrics,
                "dataset_name": dataset_name,
                "selected_model_type": selected_variant.model_name,
                "selected_variant_family": selected_variant.variant_name,
                "selected_half_life_days": selected_variant.half_life_days,
                "deployment_mode": deployment_mode,
                "training_device": resolved_device,
                "gpu_only": gpu_only,
                "split_summary": split.summary,
                "validation_variants": validation_variants,
                "test_variants": probability_test_variants,
                "decision_variants": decision_records,
                "baseline_metrics": baseline_metrics,
                "comparison_table": comparison_table,
            }
        )
        artifact_path = save_model(selected_payload) if deployed else save_candidate_model(selected_payload)

        run = ModelRun(
            model_type=f"{selected_variant.variant_name}:{selected_variant.model_name}"[:80],
            dataset_name=dataset_name,
            accuracy=float(selected_metrics["accuracy"]),
            log_loss=float(selected_metrics["log_loss"]),
            brier_score=float(selected_metrics["brier_score"]),
            calibration_json=json.dumps(
                {
                    "calibration": selected_metrics["calibration"],
                    "probability_calibration": selected_metrics.get("probability_calibration", "none"),
                    "rps": selected_metrics.get("rps"),
                }
            ),
            confusion_matrix_json=json.dumps(selected_metrics["confusion_matrix"]),
            split_summary_json=json.dumps(split.summary),
            variant_metrics_json=json.dumps(
                {
                    "validation": validation_variants,
                    "test_probability": probability_test_variants,
                    "test_decision": decision_records,
                    "baseline": baseline_metrics,
                    "comparison_table": comparison_table,
                    "previous_deployed_metrics": previous_metrics,
                    "deployed": deployed,
                }
            ),
            half_life_days=int(selected_variant.half_life_days) if isinstance(selected_variant.half_life_days, int) else None,
            artifact_path=str(artifact_path),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        return {
            "model_run_id": run.id,
            "artifact_path": str(artifact_path),
            "deployed": deployed,
            "deployment_mode": deployment_mode,
            "training_device": resolved_device,
            "gpu_only": gpu_only,
            "previous_deployed_metrics": previous_metrics,
            "selected_model_type": selected_variant.model_name,
            "selected_variant_family": selected_variant.variant_name,
            "selected_half_life_days": selected_variant.half_life_days,
            "split_summary": split.summary,
            "baseline_metrics": baseline_metrics,
            "comparison_table": comparison_table,
            **selected_metrics,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train match result classifier.")
    parser.add_argument("--dataset-name", default="football-data-csv")
    parser.add_argument("--half-life-days", type=int, default=365, choices=[180, 365, 730])
    parser.add_argument("--single-half-life", action="store_true", help="Compare only no-decay and the selected half-life.")
    parser.add_argument("--deployment-mode", default="best_probability_model", choices=DEPLOYMENT_MODES)
    parser.add_argument("--selection-metric", default=None, help="Deprecated alias: use --deployment-mode.")
    parser.add_argument("--allow-dummy-selection", action="store_true")
    parser.add_argument("--force-deploy", action="store_true")
    parser.add_argument("--device", default="auto", choices=TRAINING_DEVICES, help="Training device for optional GPU estimators.")
    parser.add_argument("--gpu-only", action="store_true", help="Train only CUDA-capable estimators.")
    args = parser.parse_args()
    deployment_mode = args.deployment_mode
    if args.selection_metric in {"accuracy", "macro_f1"}:
        deployment_mode = "best_accuracy_model" if args.selection_metric == "accuracy" else "best_macro_f1_model"
    elif args.selection_metric in {"brier_score", "log_loss", "rps"}:
        deployment_mode = "best_probability_model"
    result = train_model(
        args.dataset_name,
        args.half_life_days,
        compare_all_decays=not args.single_half_life,
        deployment_mode=deployment_mode,
        allow_dummy_selection=args.allow_dummy_selection,
        force_deploy=args.force_deploy,
        training_device=args.device,
        gpu_only=args.gpu_only,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
