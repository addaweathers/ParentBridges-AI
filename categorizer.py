"""Local multi-label topic categorization with deterministic Hostility priority override."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config


@dataclass(frozen=True)
class CategorizationAssignment:
    """Structured predictions produced by applying thresholds and Hostility priority."""

    pred_category_1: list[str]
    pred_category_2: list[str]
    pred_cat_1_score: list[float]
    pred_cat_2_score: list[float]
    hostility_override: list[bool]


def apply_hostility_priority_and_assign(
    score_matrix: np.ndarray,
    target_labels: Sequence[str],
    primary_threshold: float = config.PRIMARY_THRESHOLD,
    secondary_ratio: float = config.SECONDARY_RATIO,
    other_penalty: float = config.OTHER_PENALTY,
    hostility_threshold: float = config.HOSTILITY_THRESHOLD,
    hostility_label: str = config.HOSTILITY_LABEL,
    no_secondary_label: str = config.NO_SECONDARY_LABEL,
    unclassified_label: str = config.UNCLASSIFIED_LABEL,
    other_label: str = config.OTHER_LABEL,
) -> CategorizationAssignment:
    """Assign primary & secondary predictions with deterministic Hostility priority.

    Priority rules:
    1. Apply `other_penalty` to `"Other"` during ranking (true unpenalized scores are reported).
    2. Compute initial top-1 (`raw_cat_1`) and top-2 (`raw_cat_2`) candidates using
       `primary_threshold` and `secondary_ratio`.
    3. Deterministic Hostility override:
       - If `"Hostility"` already ranks #1 (`raw_cat_1 == "Hostility"`), keep it as
         `pred_category_1` and retain the top non-Hostility secondary topic if it meets
         `secondary_ratio` (else `"No Secondary Category"`).
       - If `"Hostility"` qualifies as #2 (`raw_cat_2 == "Hostility"`) OR its raw score
         strictly exceeds `hostility_threshold` (default `0.55`), force
         `pred_category_1 = "Hostility"`, shift the highest-scoring non-Hostility topic
         into `pred_category_2` (unless `"Unclassified"`), and mark `hostility_override = True`.
    """
    labels = list(target_labels)
    other_idx = labels.index(other_label) if other_label in labels else None
    hostility_idx = labels.index(hostility_label) if hostility_label in labels else None

    pred_cat_1: list[str] = []
    pred_cat_2: list[str] = []
    pred_score_1: list[float] = []
    pred_score_2: list[float] = []
    overrides: list[bool] = []

    for raw_scores in score_matrix:
        adjusted_scores = np.array(raw_scores, dtype=float, copy=True)
        if other_idx is not None:
            adjusted_scores[other_idx] -= other_penalty

        sorted_indices = np.argsort(adjusted_scores)[::-1]
        top_idx = int(sorted_indices[0])
        has_second = len(sorted_indices) > 1
        second_idx = int(sorted_indices[1]) if has_second else top_idx

        top_score = float(raw_scores[top_idx])
        second_score = float(raw_scores[second_idx]) if has_second else 0.0

        raw_cat_1 = (
            labels[top_idx] if top_score >= primary_threshold else unclassified_label
        )
        raw_cat_2 = (
            labels[second_idx]
            if (
                has_second
                and raw_cat_1 != unclassified_label
                and second_score >= (top_score * secondary_ratio)
            )
            else no_secondary_label
        )

        if hostility_idx is not None:
            hostility_score = float(raw_scores[hostility_idx])
            hostility_is_top1 = raw_cat_1 == hostility_label
            hostility_is_top2 = raw_cat_2 == hostility_label
            hostility_exceeds_threshold = hostility_score > hostility_threshold

            if hostility_is_top1:
                cat_1 = hostility_label
                score_1 = hostility_score
                cat_2 = raw_cat_2
                score_2 = second_score
                override_applied = False
            elif hostility_is_top2 or hostility_exceeds_threshold:
                cat_1 = hostility_label
                score_1 = hostility_score
                # Demote highest-scoring non-Hostility substantive topic to secondary
                cat_2 = (
                    raw_cat_1
                    if raw_cat_1 != unclassified_label
                    else no_secondary_label
                )
                score_2 = top_score
                override_applied = True
            else:
                cat_1 = raw_cat_1
                score_1 = top_score
                cat_2 = raw_cat_2
                score_2 = second_score
                override_applied = False
        else:
            cat_1 = raw_cat_1
            score_1 = top_score
            cat_2 = raw_cat_2
            score_2 = second_score
            override_applied = False

        pred_cat_1.append(cat_1)
        pred_cat_2.append(cat_2)
        pred_score_1.append(round(score_1, 3))
        pred_score_2.append(round(score_2, 3))
        overrides.append(override_applied)

    return CategorizationAssignment(
        pred_category_1=pred_cat_1,
        pred_category_2=pred_cat_2,
        pred_cat_1_score=pred_score_1,
        pred_cat_2_score=pred_score_2,
        hostility_override=overrides,
    )


class TopicCategorizer:
    """Zero-shot & few-shot CV topic classifier backed by local BAAI/bge-base-en-v1.5."""

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL_NAME,
        local_files_only: bool = config.LOCAL_FILES_ONLY,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._embedder = None

    @property
    def embedder(self):
        """Return the lazily loaded local SentenceTransformer instance."""
        self._load_embedder()
        return self._embedder

    def _load_embedder(self) -> None:
        if self._embedder is not None:
            return

        config.configure_local_environment()

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Topic categorization requires 'sentence-transformers'. "
                "Install dependencies from requirements.txt."
            ) from exc

        resolved = config.resolve_local_model_path(self.model_name)
        try:
            self._embedder = SentenceTransformer(
                resolved, local_files_only=self.local_files_only
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to load local embedding model '{resolved}' "
                f"(local_files_only={self.local_files_only}). "
                "Ensure BAAI/bge-base-en-v1.5 is cached locally or placed under ./models/."
            ) from exc

    def _resolve_training_label_col(self, df: pd.DataFrame) -> str:
        """Select manual primary label column for few-shot CV training."""
        if config.GT_CAT_1_COL in df.columns and df[config.GT_CAT_1_COL].notna().any():
            return config.GT_CAT_1_COL
        if (
            config.LEGACY_LABEL_COL in df.columns
            and df[config.LEGACY_LABEL_COL].notna().any()
        ):
            return config.LEGACY_LABEL_COL
        raise ValueError(
            "Few-Shot CV mode requires ground-truth manual labels in "
            f"'{config.GT_CAT_1_COL}' (or '{config.LEGACY_LABEL_COL}')."
        )

    def categorize_dataframe(
        self,
        df: pd.DataFrame,
        clean_labels: Sequence[str],
        category_definitions: Sequence[str],
        use_few_shot_cv: bool = False,
        primary_threshold: float = config.PRIMARY_THRESHOLD,
        secondary_ratio: float = config.SECONDARY_RATIO,
        other_penalty: float = config.OTHER_PENALTY,
        hostility_threshold: float = config.HOSTILITY_THRESHOLD,
        show_progress_bar: bool = False,
    ) -> tuple[pd.DataFrame, np.ndarray, str, list[str]]:
        """Classify messages and write model outputs to pred_category_1 / pred_category_2.

        Manual ground-truth columns (`category_1`, `category_2`) are never modified.
        """
        self._load_embedder()
        assert self._embedder is not None

        out = df.copy()
        messages = out[config.TEXT_COL].astype(str).tolist()
        msg_embeddings = self._embedder.encode(
            messages,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )

        if not use_few_shot_cv:
            cat_embeddings = self._embedder.encode(
                list(category_definitions),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            score_matrix = cosine_similarity(msg_embeddings, cat_embeddings)
            target_labels = list(clean_labels)
            mode_name = "ZERO-SHOT SEMANTIC CLASSIFICATION (bge-base-en-v1.5)"
        else:
            label_col = self._resolve_training_label_col(out)
            labeled_mask = out[label_col].notna().to_numpy()
            X_labeled = msg_embeddings[labeled_mask]
            y_labeled = (
                out.loc[labeled_mask, label_col].astype(str).str.strip().to_numpy()
            )

            class_counts = pd.Series(y_labeled).value_counts()
            valid_classes = class_counts[class_counts >= 2].index.tolist()
            if len(valid_classes) < 2:
                raise ValueError(
                    "Few-Shot CV requires at least 2 classes with >= 2 labeled examples each."
                )

            # Filter training mask to classes with >= 2 samples for stratified splitting
            trainable_mask = labeled_mask.copy()
            trainable_series = (
                out[label_col].fillna("").astype(str).str.strip().isin(valid_classes)
            )
            trainable_mask = trainable_mask & trainable_series.to_numpy()

            X_train = msg_embeddings[trainable_mask]
            y_train = (
                out.loc[trainable_mask, label_col].astype(str).str.strip().to_numpy()
            )
            min_class_count = int(pd.Series(y_train).value_counts().min())
            n_splits = max(2, min(5, min_class_count))

            clf = LogisticRegression(
                C=2.0, class_weight="balanced", max_iter=1000
            )
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

            oof_probs = cross_val_predict(
                clf, X_train, y_train, cv=skf, method="predict_proba"
            )
            clf.fit(X_train, y_train)
            target_labels = list(clf.classes_)

            score_matrix = np.zeros((len(out), len(target_labels)), dtype=float)
            score_matrix[trainable_mask] = oof_probs
            if (~trainable_mask).any():
                score_matrix[~trainable_mask] = clf.predict_proba(
                    msg_embeddings[~trainable_mask]
                )
            mode_name = (
                f"{n_splits}-FOLD CROSS-VALIDATED EMBEDDING CLASSIFIER "
                "(bge-base-en-v1.5)"
            )

        assignment = apply_hostility_priority_and_assign(
            score_matrix=score_matrix,
            target_labels=target_labels,
            primary_threshold=primary_threshold,
            secondary_ratio=secondary_ratio,
            other_penalty=other_penalty,
            hostility_threshold=hostility_threshold,
        )

        out[config.PRED_CAT_1_COL] = assignment.pred_category_1
        out[config.PRED_CAT_2_COL] = assignment.pred_category_2
        out[config.PRED_CAT_1_SCORE_COL] = assignment.pred_cat_1_score
        out[config.PRED_CAT_2_SCORE_COL] = assignment.pred_cat_2_score
        out[config.HOSTILITY_OVERRIDE_COL] = assignment.hostility_override

        return out, msg_embeddings, mode_name, target_labels
