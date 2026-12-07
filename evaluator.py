"""Two-label ground-truth model validation and Markdown (.md) metric exporter.

All validation scores, confusion matrices, and per-class reports are written strictly
to Markdown files on disk and never surfaced in the Gradio UI.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import MultiLabelBinarizer

import config

_IGNORED_ACTIVE_LABELS: frozenset[str] = frozenset(
    {config.NO_SECONDARY_LABEL, config.UNCLASSIFIED_LABEL, "", "nan", "None"}
)

MISSING_GROUND_TRUTH_MESSAGE: str = (
    "There were no pre-defined ground-truth categories found in the uploaded file. "
    "Model performance metrics (e.g., Accuracy, Precision, Recall, F1) are not available."
)


def _has_valid_labels(series: pd.Series) -> bool:
    """Return True if a Series contains at least one non-null, non-empty label value."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    cleaned = non_null.astype(str).str.strip()
    valid = ~cleaned.isin({"", "nan", "None", "<NA>"})
    return bool(valid.any())


def has_ground_truth(df: pd.DataFrame) -> bool:
    """Return True if valid non-null manual ground-truth labels exist in the DataFrame."""
    if config.GT_CAT_1_COL in df.columns and _has_valid_labels(df[config.GT_CAT_1_COL]):
        return True
    if config.LEGACY_LABEL_COL in df.columns and _has_valid_labels(df[config.LEGACY_LABEL_COL]):
        return True
    return False


def _clean_label_value(value: Any, default: str) -> str:
    if pd.isna(value):
        return default
    cleaned = str(value).strip()
    return cleaned if cleaned else default


def _active_label_set(cat_1: str, cat_2: str) -> set[str]:
    labels: set[str] = set()
    if cat_1 not in _IGNORED_ACTIVE_LABELS:
        labels.add(cat_1)
    if cat_2 not in _IGNORED_ACTIVE_LABELS:
        labels.add(cat_2)
    return labels


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _dataframe_to_markdown_table(df: pd.DataFrame, index_name: str = "Label") -> str:
    headers = [index_name] + [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(_md_escape(h) for h in headers) + " |",
        "| :--- | " + " | ".join("---:" for _ in df.columns) + " |",
    ]
    for idx, row in df.iterrows():
        cells = [_md_escape(idx)] + [_md_escape(v) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def evaluate_predictions(
    df: pd.DataFrame,
    mode_name: str = "ZERO-SHOT SEMANTIC CLASSIFICATION",
    dataset_name: str = "categorized_messages.csv",
    primary_threshold: float = config.PRIMARY_THRESHOLD,
    secondary_ratio: float = config.SECONDARY_RATIO,
    hostility_threshold: float = config.HOSTILITY_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate two-label predictions (`pred_category_1`, `pred_category_2`) against
    two manual ground-truth labels (`category_1`, `category_2`).
    """
    if config.PRED_CAT_1_COL not in df.columns or config.PRED_CAT_2_COL not in df.columns:
        raise ValueError(
            f"DataFrame must contain '{config.PRED_CAT_1_COL}' and '{config.PRED_CAT_2_COL}'."
        )

    using_two_label_schema = (
        config.GT_CAT_1_COL in df.columns and df[config.GT_CAT_1_COL].notna().any()
    )
    gt_1_col = config.GT_CAT_1_COL if using_two_label_schema else config.LEGACY_LABEL_COL

    if gt_1_col not in df.columns or not df[gt_1_col].notna().any():
        raise ValueError(
            f"No ground-truth labels found in '{config.GT_CAT_1_COL}' or '{config.LEGACY_LABEL_COL}'."
        )

    eval_df = df.dropna(subset=[gt_1_col]).copy()
    gt_1 = eval_df[gt_1_col].apply(lambda v: _clean_label_value(v, config.UNCLASSIFIED_LABEL))
    if using_two_label_schema and config.GT_CAT_2_COL in eval_df.columns:
        gt_2 = eval_df[config.GT_CAT_2_COL].apply(
            lambda v: _clean_label_value(v, config.NO_SECONDARY_LABEL)
        )
    else:
        gt_2 = pd.Series(config.NO_SECONDARY_LABEL, index=eval_df.index)

    pred_1 = eval_df[config.PRED_CAT_1_COL].apply(
        lambda v: _clean_label_value(v, config.UNCLASSIFIED_LABEL)
    )
    pred_2 = eval_df[config.PRED_CAT_2_COL].apply(
        lambda v: _clean_label_value(v, config.NO_SECONDARY_LABEL)
    )

    n_rows = len(eval_df)

    # 1. Primary slot (Top-1) metrics: pred_category_1 vs ground-truth category_1
    primary_acc = float(accuracy_score(gt_1, pred_1))
    prim_macro_p, prim_macro_r, prim_macro_f1, _ = precision_recall_fscore_support(
        gt_1, pred_1, average="macro", zero_division=0
    )
    prim_weighted_p, prim_weighted_r, prim_weighted_f1, _ = (
        precision_recall_fscore_support(
            gt_1, pred_1, average="weighted", zero_division=0
        )
    )

    primary_labels = sorted(set(gt_1.unique()) | set(pred_1.unique()))
    primary_class_report = classification_report(
        gt_1, pred_1, labels=primary_labels, output_dict=True, zero_division=0
    )
    primary_cm = confusion_matrix(gt_1, pred_1, labels=primary_labels)
    primary_cm_df = pd.DataFrame(
        primary_cm,
        index=[f"True: {lbl}" for lbl in primary_labels],
        columns=[f"Pred: {lbl}" for lbl in primary_labels],
    )

    # 2. Two-label ground-truth metrics ({gt_1, gt_2} vs {pred_1, pred_2})
    gt_sets = [_active_label_set(a, b) for a, b in zip(gt_1, gt_2)]
    pred_sets = [_active_label_set(a, b) for a, b in zip(pred_1, pred_2)]

    top1_in_gt_set = np.array(
        [p1 in gset for p1, gset in zip(pred_1, gt_sets)], dtype=bool
    )
    top2_any_match = np.array(
        [len(pset & gset) > 0 for pset, gset in zip(pred_sets, gt_sets)], dtype=bool
    )
    gt1_in_pred_set = np.array(
        [g1 in pset for g1, pset in zip(gt_1, pred_sets)], dtype=bool
    )
    exact_set_match = np.array(
        [pset == gset for pset, gset in zip(pred_sets, gt_sets)], dtype=bool
    )
    ordered_exact_match = ((pred_1 == gt_1) & (pred_2 == gt_2)).to_numpy(dtype=bool)

    all_active_topics = sorted(
        set().union(*gt_sets, *pred_sets) if n_rows > 0 else set()
    )
    mlb = MultiLabelBinarizer(classes=all_active_topics)
    Y_true_bin = mlb.fit_transform(gt_sets)
    Y_pred_bin = mlb.transform(pred_sets)

    ml_micro_p, ml_micro_r, ml_micro_f1, _ = precision_recall_fscore_support(
        Y_true_bin, Y_pred_bin, average="micro", zero_division=0
    )
    ml_macro_p, ml_macro_r, ml_macro_f1, _ = precision_recall_fscore_support(
        Y_true_bin, Y_pred_bin, average="macro", zero_division=0
    )
    ml_weighted_p, ml_weighted_r, ml_weighted_f1, _ = precision_recall_fscore_support(
        Y_true_bin, Y_pred_bin, average="weighted", zero_division=0
    )
    ml_samples_p, ml_samples_r, ml_samples_f1, _ = precision_recall_fscore_support(
        Y_true_bin, Y_pred_bin, average="samples", zero_division=0
    )

    per_topic_p, per_topic_r, per_topic_f1, per_topic_sup = (
        precision_recall_fscore_support(
            Y_true_bin, Y_pred_bin, average=None, zero_division=0
        )
    )
    multilabel_per_topic = [
        {
            "topic": topic,
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "support": int(sup),
        }
        for topic, p, r, f1, sup in zip(
            all_active_topics, per_topic_p, per_topic_r, per_topic_f1, per_topic_sup
        )
    ]

    # 3. Hostility Priority Audit (binary primary-slot detection)
    true_hostile = (gt_1 == config.HOSTILITY_LABEL).to_numpy(dtype=bool)
    pred_hostile = (pred_1 == config.HOSTILITY_LABEL).to_numpy(dtype=bool)
    h_tp = int(np.sum(true_hostile & pred_hostile))
    h_fp = int(np.sum((~true_hostile) & pred_hostile))
    h_fn = int(np.sum(true_hostile & (~pred_hostile)))
    h_tn = int(np.sum((~true_hostile) & (~pred_hostile)))
    h_prec = h_tp / (h_tp + h_fp) if (h_tp + h_fp) > 0 else 0.0
    h_rec = h_tp / (h_tp + h_fn) if (h_tp + h_fn) > 0 else 0.0
    h_f1 = (
        (2 * h_prec * h_rec) / (h_prec + h_rec) if (h_prec + h_rec) > 0 else 0.0
    )

    if config.HOSTILITY_OVERRIDE_COL in eval_df.columns:
        override_mask = eval_df[config.HOSTILITY_OVERRIDE_COL].astype(bool).to_numpy()
    else:
        override_mask = np.zeros(n_rows, dtype=bool)
    override_total = int(np.sum(override_mask))
    override_tp = int(np.sum(override_mask & true_hostile))
    override_fp = int(np.sum(override_mask & (~true_hostile)))

    unclassified_count = int((pred_1 == config.UNCLASSIFIED_LABEL).sum())
    unclassified_pct = (unclassified_count / n_rows) * 100.0 if n_rows > 0 else 0.0

    # 4. Misclassified rows (primary mismatch)
    mistakes: list[dict[str, Any]] = []
    for row_pos, (_, row) in enumerate(eval_df.iterrows()):
        g1 = gt_1.iloc[row_pos]
        g2 = gt_2.iloc[row_pos]
        p1 = pred_1.iloc[row_pos]
        p2 = pred_2.iloc[row_pos]
        if p1 != g1:
            mistakes.append(
                {
                    "parent": row.get(config.PARENT_COL, "Unknown Parent"),
                    "gt_1": g1,
                    "gt_2": g2,
                    "pred_1": p1,
                    "pred_1_score": row.get(config.PRED_CAT_1_SCORE_COL, ""),
                    "pred_2": p2,
                    "pred_2_score": row.get(config.PRED_CAT_2_SCORE_COL, ""),
                    "any_match": bool(top2_any_match[row_pos]),
                    "override": bool(override_mask[row_pos]),
                    "message": row.get(config.TEXT_COL, ""),
                }
            )

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "mode_name": mode_name,
        "dataset_name": dataset_name,
        "evaluated_rows": n_rows,
        "total_rows": len(df),
        "ground_truth_schema": (
            f"{config.GT_CAT_1_COL} + {config.GT_CAT_2_COL}"
            if using_two_label_schema
            else f"{config.LEGACY_LABEL_COL} (single-label fallback)"
        ),
        "primary_threshold": primary_threshold,
        "secondary_ratio": secondary_ratio,
        "hostility_threshold": hostility_threshold,
        "unclassified_count": unclassified_count,
        "unclassified_pct": unclassified_pct,
        # Primary slot metrics
        "primary_accuracy": primary_acc,
        "primary_macro_precision": float(prim_macro_p),
        "primary_macro_recall": float(prim_macro_r),
        "primary_macro_f1": float(prim_macro_f1),
        "primary_weighted_precision": float(prim_weighted_p),
        "primary_weighted_recall": float(prim_weighted_r),
        "primary_weighted_f1": float(prim_weighted_f1),
        "primary_labels": primary_labels,
        "primary_class_report": primary_class_report,
        "primary_confusion_matrix": primary_cm_df,
        # Two-label metrics
        "top1_matches_any_gt": float(top1_in_gt_set.mean()) if n_rows else 0.0,
        "top2_any_match_accuracy": float(top2_any_match.mean()) if n_rows else 0.0,
        "primary_gt_in_top2_accuracy": float(gt1_in_pred_set.mean()) if n_rows else 0.0,
        "exact_set_match_accuracy": float(exact_set_match.mean()) if n_rows else 0.0,
        "ordered_exact_match_accuracy": float(ordered_exact_match.mean()) if n_rows else 0.0,
        "multilabel_micro_precision": float(ml_micro_p),
        "multilabel_micro_recall": float(ml_micro_r),
        "multilabel_micro_f1": float(ml_micro_f1),
        "multilabel_macro_precision": float(ml_macro_p),
        "multilabel_macro_recall": float(ml_macro_r),
        "multilabel_macro_f1": float(ml_macro_f1),
        "multilabel_weighted_precision": float(ml_weighted_p),
        "multilabel_weighted_recall": float(ml_weighted_r),
        "multilabel_weighted_f1": float(ml_weighted_f1),
        "multilabel_samples_precision": float(ml_samples_p),
        "multilabel_samples_recall": float(ml_samples_r),
        "multilabel_samples_f1": float(ml_samples_f1),
        "multilabel_per_topic": multilabel_per_topic,
        # Hostility audit
        "hostility_audit": {
            "tp": h_tp,
            "fp": h_fp,
            "fn": h_fn,
            "tn": h_tn,
            "precision": float(h_prec),
            "recall": float(h_rec),
            "f1": float(h_f1),
            "overrides_triggered": override_total,
            "override_true_positives": override_tp,
            "override_false_positives": override_fp,
        },
        "mistakes": mistakes,
    }


def format_evaluation_markdown(metrics: dict[str, Any]) -> str:
    """Render evaluation metrics, confusion matrix, and error analysis as Markdown."""
    ha = metrics["hostility_audit"]
    lines = [
        "# Model Evaluation & Validation Metrics",
        "",
        "| Metadata | Value |",
        "| :--- | :--- |",
        f"| Generated | {metrics['generated_utc']} |",
        f"| Classification Mode | {metrics['mode_name']} |",
        f"| Dataset | `{metrics['dataset_name']}` |",
        f"| Ground-Truth Schema | `{metrics['ground_truth_schema']}` |",
        f"| Evaluated Messages | {metrics['evaluated_rows']} / {metrics['total_rows']} |",
        f"| Primary Threshold | {metrics['primary_threshold']} |",
        f"| Secondary Ratio | {metrics['secondary_ratio']} |",
        f"| Hostility Priority Threshold | > {metrics['hostility_threshold']} |",
        f"| Unclassified Rate | {metrics['unclassified_count']} / {metrics['evaluated_rows']} ({metrics['unclassified_pct']:.2f}%) |",
        "",
        "## Two-Label Ground-Truth Summary (`category_1`, `category_2` vs `pred_category_1`, `pred_category_2`)",
        "",
        "| Metric | Score | Percentage |",
        "| :--- | ---: | ---: |",
        f"| Top-1 Primary Accuracy (`pred_category_1 == category_1`) | {metrics['primary_accuracy']:.4f} | {metrics['primary_accuracy'] * 100:.2f}% |",
        f"| Top-1 Matches Either Ground-Truth Label (`pred_1 ∈ {{gt_1, gt_2}}`) | {metrics['top1_matches_any_gt']:.4f} | {metrics['top1_matches_any_gt'] * 100:.2f}% |",
        f"| Primary Ground Truth Captured in Top-2 (`gt_1 ∈ {{pred_1, pred_2}}`) | {metrics['primary_gt_in_top2_accuracy']:.4f} | {metrics['primary_gt_in_top2_accuracy'] * 100:.2f}% |",
        f"| Top-2 / Any-Match Accuracy (`{{pred_1, pred_2}} ∩ {{gt_1, gt_2}} ≠ ∅`) | {metrics['top2_any_match_accuracy']:.4f} | {metrics['top2_any_match_accuracy'] * 100:.2f}% |",
        f"| Exact Unordered Label-Set Match (`{{pred_1, pred_2}} == {{gt_1, gt_2}}`) | {metrics['exact_set_match_accuracy']:.4f} | {metrics['exact_set_match_accuracy'] * 100:.2f}% |",
        f"| Exact Ordered Two-Label Match (`pred_1 == gt_1` & `pred_2 == gt_2`) | {metrics['ordered_exact_match_accuracy']:.4f} | {metrics['ordered_exact_match_accuracy'] * 100:.2f}% |",
        "",
        "## Aggregate Precision, Recall & F1",
        "",
        "| Evaluation Basis | Precision | Recall | F1-Score |",
        "| :--- | ---: | ---: | ---: |",
        f"| Primary Slot (Macro) | {metrics['primary_macro_precision']:.4f} | {metrics['primary_macro_recall']:.4f} | {metrics['primary_macro_f1']:.4f} |",
        f"| Primary Slot (Weighted) | {metrics['primary_weighted_precision']:.4f} | {metrics['primary_weighted_recall']:.4f} | {metrics['primary_weighted_f1']:.4f} |",
        f"| Two-Label Set (Micro) | {metrics['multilabel_micro_precision']:.4f} | {metrics['multilabel_micro_recall']:.4f} | {metrics['multilabel_micro_f1']:.4f} |",
        f"| Two-Label Set (Macro) | {metrics['multilabel_macro_precision']:.4f} | {metrics['multilabel_macro_recall']:.4f} | {metrics['multilabel_macro_f1']:.4f} |",
        f"| Two-Label Set (Weighted) | {metrics['multilabel_weighted_precision']:.4f} | {metrics['multilabel_weighted_recall']:.4f} | {metrics['multilabel_weighted_f1']:.4f} |",
        f"| Two-Label Set (Samples Avg) | {metrics['multilabel_samples_precision']:.4f} | {metrics['multilabel_samples_recall']:.4f} | {metrics['multilabel_samples_f1']:.4f} |",
        "",
        "## Hostility Priority Audit (`category_1 == 'Hostility'` vs `pred_category_1 == 'Hostility'`)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| True Positives (TP) | {ha['tp']} |",
        f"| False Positives (FP) | {ha['fp']} |",
        f"| False Negatives (FN) | {ha['fn']} |",
        f"| True Negatives (TN) | {ha['tn']} |",
        f"| Hostility Precision | {ha['precision']:.4f} |",
        f"| Hostility Recall | {ha['recall']:.4f} |",
        f"| Hostility F1-Score | {ha['f1']:.4f} |",
        f"| Priority Overrides Triggered | {ha['overrides_triggered']} (TP: {ha['override_true_positives']}, FP: {ha['override_false_positives']}) |",
        "",
        "## Per-Topic Two-Label Performance (Active Topics Across Both Labels)",
        "",
        "| Topic | Precision | Recall | F1-Score | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for row in metrics["multilabel_per_topic"]:
        lines.append(
            f"| {_md_escape(row['topic'])} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class Primary Classification Report (`pred_category_1` vs `category_1`)",
            "",
            "| Category | Precision | Recall | F1-Score | Support |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    p_report = metrics["primary_class_report"]
    for lbl in metrics["primary_labels"]:
        entry = p_report.get(lbl, {})
        lines.append(
            f"| {_md_escape(lbl)} | {entry.get('precision', 0.0):.4f} | "
            f"{entry.get('recall', 0.0):.4f} | {entry.get('f1-score', 0.0):.4f} | "
            f"{int(entry.get('support', 0))} |"
        )

    lines.extend(
        [
            "",
            "## Primary Confusion Matrix (Rows = Manual `category_1`, Columns = Predicted `pred_category_1`)",
            "",
            _dataframe_to_markdown_table(
                metrics["primary_confusion_matrix"], index_name="True \\ Pred"
            ),
            "",
            f"## Primary Misclassifications ({len(metrics['mistakes'])} rows)",
            "",
        ]
    )

    if not metrics["mistakes"]:
        lines.append("None — 100% primary accuracy.")
    else:
        lines.extend(
            [
                "| Parent | Manual `category_1` | Manual `category_2` | Pred `pred_category_1` (Score) | Pred `pred_category_2` (Score) | Any Match | Override | Message |",
                "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
            ]
        )
        for m in metrics["mistakes"]:
            lines.append(
                f"| {_md_escape(m['parent'])} | {_md_escape(m['gt_1'])} | "
                f"{_md_escape(m['gt_2'])} | {_md_escape(m['pred_1'])} ({m['pred_1_score']}) | "
                f"{_md_escape(m['pred_2'])} ({m['pred_2_score']}) | "
                f"{'Yes' if m['any_match'] else 'No'} | "
                f"{'Yes' if m['override'] else 'No'} | "
                f"{_md_escape(m['message'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def export_evaluation_markdown(
    df: pd.DataFrame,
    output_path: Path | str = config.OUTPUT_EVALUATION_MD,
    mode_name: str = "ZERO-SHOT SEMANTIC CLASSIFICATION",
    dataset_name: str = "categorized_messages.csv",
    primary_threshold: float = config.PRIMARY_THRESHOLD,
    secondary_ratio: float = config.SECONDARY_RATIO,
    hostility_threshold: float = config.HOSTILITY_THRESHOLD,
) -> tuple[Path, dict[str, Any]]:
    """Compute two-label evaluation metrics and export them to a Markdown file."""
    metrics = evaluate_predictions(
        df=df,
        mode_name=mode_name,
        dataset_name=dataset_name,
        primary_threshold=primary_threshold,
        secondary_ratio=secondary_ratio,
        hostility_threshold=hostility_threshold,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_evaluation_markdown(metrics), encoding="utf-8")
    return path, metrics


def export_missing_ground_truth_markdown(
    output_path: Path | str = config.OUTPUT_EVALUATION_MD,
    mode_name: str = "ZERO-SHOT SEMANTIC CLASSIFICATION",
    dataset_name: str = "uploaded_messages",
) -> Path:
    """Write a brief Markdown note when metrics were requested without ground-truth labels."""
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Model Evaluation & Validation Metrics",
        "",
        "| Metadata | Value |",
        "| :--- | :--- |",
        f"| Generated | {generated_utc} |",
        f"| Classification Mode | {mode_name} |",
        f"| Dataset | `{dataset_name}` |",
        "",
        "## Notice",
        "",
        MISSING_GROUND_TRUTH_MESSAGE,
        "",
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_optional_evaluation(
    df: pd.DataFrame,
    calculate_metrics: bool = False,
    output_path: Path | str = config.OUTPUT_EVALUATION_MD,
    mode_name: str = "ZERO-SHOT SEMANTIC CLASSIFICATION",
    dataset_name: str = "categorized_messages.csv",
    primary_threshold: float = config.PRIMARY_THRESHOLD,
    secondary_ratio: float = config.SECONDARY_RATIO,
    hostility_threshold: float = config.HOSTILITY_THRESHOLD,
) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """Conditionally run two-label evaluation based on user toggle and ground-truth availability.

    Returns `(evaluation_md_path, metrics_dict, status_notice)`:
    - `calculate_metrics=False`: skips all evaluation calculations and writes no metrics report.
    - `calculate_metrics=True` with valid ground truth: exports full Markdown metrics tables.
    - `calculate_metrics=True` without ground truth: writes a brief Markdown notice and returns
      `MISSING_GROUND_TRUTH_MESSAGE` without raising an exception.
    """
    if not calculate_metrics:
        return None, None, None

    if not has_ground_truth(df):
        notice_path = export_missing_ground_truth_markdown(
            output_path=output_path,
            mode_name=mode_name,
            dataset_name=dataset_name,
        )
        return notice_path, None, MISSING_GROUND_TRUTH_MESSAGE

    eval_path, metrics = export_evaluation_markdown(
        df=df,
        output_path=output_path,
        mode_name=mode_name,
        dataset_name=dataset_name,
        primary_threshold=primary_threshold,
        secondary_ratio=secondary_ratio,
        hostility_threshold=hostility_threshold,
    )
    return eval_path, metrics, None


def export_message_summary_markdown(
    df: pd.DataFrame,
    clean_labels: Sequence[str],
    dataset_name: str = "categorized_messages.csv",
    output_path: Path | str = config.OUTPUT_SUMMARY_MD,
    evaluation_note: str | None = None,
) -> Path:
    """Export descriptive parent message counts and topic breakdowns to Markdown."""
    summary_df = df.copy()
    summary_df[config.PARENT_COL] = (
        summary_df[config.PARENT_COL]
        .fillna("Unknown Parent")
        .astype(str)
        .str.strip()
    )
    summary_df[config.PRED_CAT_1_COL] = (
        summary_df[config.PRED_CAT_1_COL].astype(str).str.strip()
    )
    summary_df[config.PRED_CAT_2_COL] = (
        summary_df[config.PRED_CAT_2_COL].astype(str).str.strip()
    )

    has_gt = config.GT_CAT_1_COL in summary_df.columns and _has_valid_labels(
        summary_df[config.GT_CAT_1_COL]
    )

    total_messages = len(summary_df)
    parent_counts = summary_df[config.PARENT_COL].value_counts()

    cat_pool = (
        set(clean_labels)
        | set(summary_df[config.PRED_CAT_1_COL].unique())
        | set(summary_df[config.PRED_CAT_2_COL].unique())
    )
    if has_gt:
        cat_pool |= set(summary_df[config.GT_CAT_1_COL].dropna().astype(str).str.strip().unique())
        if config.GT_CAT_2_COL in summary_df.columns:
            cat_pool |= set(
                summary_df[config.GT_CAT_2_COL].dropna().astype(str).str.strip().unique()
            )
    all_categories = sorted(cat_pool)

    lines = [
        "# Message Data & Parent Category Summary",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Dataset | `{dataset_name}` |",
        f"| Total Messages | {total_messages} |",
        "",
        "## Total Messages by Parent",
        "",
        "| Parent | Messages | Share |",
        "| :--- | ---: | ---: |",
    ]

    ordered_parents = config.sort_parent_labels(list(parent_counts.index))

    for parent in ordered_parents:
        count = int(parent_counts.get(parent, 0))
        pct = (count / total_messages) * 100.0 if total_messages > 0 else 0.0
        lines.append(f"| {_md_escape(parent)} | {count} | {pct:.2f}% |")

    lines.extend(["", "## Category Counts by Parent", ""])

    for parent in ordered_parents:
        count = int(parent_counts.get(parent, 0))
        subset = summary_df[summary_df[config.PARENT_COL] == parent]
        pred1_counts = subset[config.PRED_CAT_1_COL].value_counts()
        pred2_counts = subset[config.PRED_CAT_2_COL].value_counts()

        data: dict[str, list[int]] = {
            "Pred_Category_1": [int(pred1_counts.get(cat, 0)) for cat in all_categories],
            "Pred_Category_2": [int(pred2_counts.get(cat, 0)) for cat in all_categories],
        }
        if has_gt:
            gt1_counts = (
                subset[config.GT_CAT_1_COL].fillna("Unlabeled").astype(str).str.strip().value_counts()
            )
            gt2_counts = (
                subset[config.GT_CAT_2_COL].fillna(config.NO_SECONDARY_LABEL).astype(str).str.strip().value_counts()
                if config.GT_CAT_2_COL in subset.columns
                else pd.Series(dtype=int)
            )
            data = {
                "Manual_Category_1": [int(gt1_counts.get(cat, 0)) for cat in all_categories],
                "Manual_Category_2": [int(gt2_counts.get(cat, 0)) for cat in all_categories],
                **data,
            }

        table = pd.DataFrame(data, index=all_categories)
        table = table[table.sum(axis=1) > 0]

        lines.extend(
            [
                f"### {parent} (Total Messages: {int(count)})",
                "",
                _dataframe_to_markdown_table(table, index_name="Category"),
                "",
            ]
        )

    if evaluation_note:
        lines.extend(
            [
                "## Model Performance Metrics",
                "",
                evaluation_note,
                "",
            ]
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
