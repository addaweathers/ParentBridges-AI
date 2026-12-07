"""Explainability attribution (Leave-One-Out perturbation & clause matching) and Markdown export."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config


def explain_predictions(
    messages: Sequence[str],
    msg_embeddings: np.ndarray,
    pred_cat_1_list: Sequence[str],
    pred_cat_1_scores: Sequence[float],
    categories: dict[str, dict[str, str]],
    clean_labels: Sequence[str],
    embedder: Any,
    hostility_overrides: Sequence[bool] | None = None,
    top_k_phrases: int = 3,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Explain each message's primary prediction via clause matching & LOO perturbation.

    1. Leave-One-Out 3-word sliding window perturbation (identifies driving SMS phrases).
    2. Clause-level definition matching against `categories.json`.
    """
    full_defs = [
        f"{categories[str(i)]['name']}: {categories[str(i)]['definition']}"
        for i in range(len(categories))
    ]
    full_def_embs = embedder.encode(
        full_defs, normalize_embeddings=True, show_progress_bar=False
    )

    label_to_clauses: dict[str, list[str]] = {}
    label_to_clause_embs: dict[str, np.ndarray] = {}
    for i, label in enumerate(clean_labels):
        raw_def = categories[str(i)]["definition"]
        clauses = [c.strip().rstrip(".") for c in raw_def.split(",") if c.strip()]
        label_to_clauses[label] = clauses
        label_to_clause_embs[label] = embedder.encode(
            clauses, normalize_embeddings=True, show_progress_bar=False
        )

    overrides = (
        list(hostility_overrides)
        if hostility_overrides is not None
        else [False] * len(messages)
    )

    explanations: list[str] = []
    structured_records: list[dict[str, Any]] = []

    for idx, (msg, pred_label, base_score, was_override) in enumerate(
        zip(messages, pred_cat_1_list, pred_cat_1_scores, overrides)
    ):
        override_prefix = "[Hostility Priority Override] " if was_override else ""

        if pred_label == config.UNCLASSIFIED_LABEL or pred_label not in clean_labels:
            explanations.append("No confident category match.")
            structured_records.append(
                {
                    "index": idx,
                    "message": msg,
                    "pred_label": pred_label,
                    "base_score": float(base_score),
                    "best_clause": None,
                    "clause_sim": 0.0,
                    "drivers": [],
                    "max_drop": 0.0,
                    "short_msg": False,
                    "hostility_override": bool(was_override),
                }
            )
            continue

        cat_idx = list(clean_labels).index(pred_label)
        target_def_emb = full_def_embs[cat_idx]

        # A. Closest matching concept clause in categories.json
        clause_sims = cosine_similarity(
            msg_embeddings[idx].reshape(1, -1), label_to_clause_embs[pred_label]
        )[0]
        best_clause_idx = int(np.argmax(clause_sims))
        best_clause = label_to_clauses[pred_label][best_clause_idx]
        best_clause_sim = float(clause_sims[best_clause_idx])

        # B. Leave-One-Out 3-word window perturbation
        words = re.findall(r"\S+", msg)
        if len(words) <= 3:
            explanations.append(
                f"{override_prefix}Matched concept: '{best_clause}' | "
                f"Full short message drove score ({base_score})"
            )
            structured_records.append(
                {
                    "index": idx,
                    "message": msg,
                    "pred_label": pred_label,
                    "base_score": float(base_score),
                    "best_clause": best_clause,
                    "clause_sim": best_clause_sim,
                    "drivers": [],
                    "max_drop": 0.0,
                    "short_msg": True,
                    "hostility_override": bool(was_override),
                }
            )
            continue

        window_size = 3
        chunks: list[str] = []
        masked_texts: list[str] = []
        for start in range(0, len(words), window_size):
            chunk = " ".join(words[start : start + window_size])
            masked_msg = " ".join(words[:start] + words[start + window_size :])
            chunks.append(chunk)
            masked_texts.append(masked_msg)

        masked_embs = embedder.encode(
            masked_texts, normalize_embeddings=True, show_progress_bar=False
        )
        masked_sims = cosine_similarity(
            masked_embs, target_def_emb.reshape(1, -1)
        ).flatten()

        # Recompute base cosine similarity against full definition so drops are on the same scale
        true_base_sim = float(
            cosine_similarity(
                msg_embeddings[idx].reshape(1, -1), target_def_emb.reshape(1, -1)
            )[0, 0]
        )
        drops = true_base_sim - masked_sims
        top_indices = np.argsort(drops)[::-1][:top_k_phrases]

        valid_drivers = [
            (chunks[i], float(drops[i])) for i in top_indices if drops[i] > 0.005
        ]
        driver_strs = [
            f'"{phrase}" (+{drop:.3f})' for phrase, drop in valid_drivers
        ]
        driver_str = (
            ", ".join(driver_strs)
            if driver_strs
            else "Distributed across full message"
        )

        explanations.append(
            f"{override_prefix}Key phrases: {driver_str} | Matched rule: '{best_clause}'"
        )
        structured_records.append(
            {
                "index": idx,
                "message": msg,
                "pred_label": pred_label,
                "base_score": float(base_score),
                "best_clause": best_clause,
                "clause_sim": best_clause_sim,
                "drivers": valid_drivers,
                "max_drop": float(np.max(drops)) if len(drops) > 0 else 0.0,
                "short_msg": False,
                "hostility_override": bool(was_override),
            }
        )

    return explanations, structured_records


def _md_escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def build_explainability_markdown(
    structured_records: Sequence[dict[str, Any]],
    explanations: Sequence[str],
    dataset_name: str,
    mode_name: str,
) -> str:
    """Format explainability perturbation and clause-matching metrics as Markdown."""
    total = len(structured_records)
    classified = [
        r for r in structured_records if r["pred_label"] != config.UNCLASSIFIED_LABEL
    ]
    short_msgs = [r for r in classified if r["short_msg"]]
    long_msgs = [r for r in classified if not r["short_msg"]]
    with_drivers = [r for r in long_msgs if len(r["drivers"]) > 0]
    distributed = [r for r in long_msgs if len(r["drivers"]) == 0]
    override_count = sum(1 for r in structured_records if r.get("hostility_override"))

    avg_clause_sim = (
        float(np.mean([r["clause_sim"] for r in classified])) if classified else 0.0
    )
    avg_max_drop = (
        float(np.mean([r["max_drop"] for r in with_drivers])) if with_drivers else 0.0
    )

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in classified:
        by_cat[rec["pred_label"]].append(rec)

    lines = [
        "# Model Explainability & Attribution Report",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Dataset File | `{dataset_name}` |",
        f"| Classification Mode | {mode_name} |",
        f"| Total Messages Analyzed | {total} |",
        f"| Classified Messages | {len(classified)} |",
        f"| Hostility Priority Overrides Applied | {override_count} |",
        "",
        "## Overall Attribution Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Short Messages (<= 3 words) | {len(short_msgs)} |",
        f"| Localized Phrase Drivers (> 0.005) | {len(with_drivers)} / {len(long_msgs)} long messages |",
        f"| Distributed Attribution (No spike) | {len(distributed)} / {len(long_msgs)} long messages |",
        f"| Mean Best-Clause Similarity | {avg_clause_sim:.4f} |",
        f"| Mean Max Score Drop (Localized) | +{avg_max_drop:.4f} |",
        "",
        "## Category-Level Explainability Breakdown",
        "",
    ]

    for cat in sorted(by_cat.keys()):
        recs = by_cat[cat]
        cat_clause_sim = float(np.mean([r["clause_sim"] for r in recs]))
        cat_drops = [r["max_drop"] for r in recs if r["drivers"]]
        cat_mean_drop = float(np.mean(cat_drops)) if cat_drops else 0.0

        clause_counts = Counter(
            r["best_clause"] for r in recs if r["best_clause"]
        )
        phrase_impacts: dict[str, list[float]] = defaultdict(list)
        for rec in recs:
            for phrase, drop in rec["drivers"]:
                phrase_impacts[phrase.lower()].append(drop)

        top_phrases = sorted(
            phrase_impacts.items(),
            key=lambda x: (len(x[1]), float(np.mean(x[1]))),
            reverse=True,
        )[:5]

        lines.extend(
            [
                f"### {cat} (n={len(recs)})",
                "",
                f"- **Avg Best-Clause Similarity:** {cat_clause_sim:.4f}",
                f"- **Avg Top Phrase Drop:** +{cat_mean_drop:.4f}",
                "- **Top Matched Definition Clauses:**",
            ]
        )
        for clause, cnt in clause_counts.most_common(3):
            pct = (cnt / len(recs)) * 100
            lines.append(f"  - `{clause}`: {cnt} ({pct:.1f}%)")

        if top_phrases:
            lines.append("- **Most Frequent Driving Phrases:**")
            for phrase, drops in top_phrases:
                lines.append(
                    f'  - `"{phrase}"` (count={len(drops)}, avg drop=+{float(np.mean(drops)):.3f})'
                )
        else:
            lines.append("- **Most Frequent Driving Phrases:** None above threshold")
        lines.append("")

    lines.extend(
        [
            "## Message-Level Attributions",
            "",
            "| # | Pred Primary | Score | Override | Explanation | Message |",
            "| ---: | :--- | ---: | :---: | :--- | :--- |",
        ]
    )

    for rec, exp in zip(structured_records, explanations):
        override_str = "Yes" if rec.get("hostility_override") else "No"
        lines.append(
            f"| {rec['index']} | {_md_escape(rec['pred_label'])} | "
            f"{rec['base_score']:.3f} | {override_str} | "
            f"{_md_escape(exp)} | {_md_escape(rec['message'])} |"
        )

    lines.append("")
    return "\n".join(lines)


def export_explainability_markdown(
    structured_records: Sequence[dict[str, Any]],
    explanations: Sequence[str],
    dataset_name: str,
    mode_name: str,
    output_path: Path | str = config.OUTPUT_EXPLAINABILITY_MD,
) -> Path:
    """Write the explainability Markdown report to disk and return the saved path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report_md = build_explainability_markdown(
        structured_records=structured_records,
        explanations=explanations,
        dataset_name=dataset_name,
        mode_name=mode_name,
    )
    path.write_text(report_md, encoding="utf-8")
    return path
