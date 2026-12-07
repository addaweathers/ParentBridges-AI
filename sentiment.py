"""Local-first RoBERTa sentiment analysis for co-parenting messages."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

import config


def has_sentiment_columns(df: pd.DataFrame) -> bool:
    """Return True if all canonical RoBERTa sentiment columns are present and populated."""
    return all(col in df.columns for col in config.SENTIMENT_COLS) and not (
        df[list(config.SENTIMENT_COLS)].isna().any().any()
    )


class LocalSentimentAnalyzer:
    """Runs local RoBERTa sentiment scoring with zero external network calls by default."""

    def __init__(
        self,
        model_name: str = config.SENTIMENT_MODEL_NAME,
        local_files_only: bool = config.LOCAL_FILES_ONLY,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self._device = None
        self._label_indices: dict[str, int] | None = None

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        config.configure_local_environment()

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local sentiment scoring requires 'torch' and 'transformers'. "
                "Install dependencies from requirements.txt."
            ) from exc

        resolved = config.resolve_local_model_path(self.model_name)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                resolved, local_files_only=self.local_files_only
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                resolved, local_files_only=self.local_files_only
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to load local sentiment model '{resolved}' "
                f"(local_files_only={self.local_files_only}). "
                "Pre-download the model into the local HuggingFace cache or ./models/ "
                "directory before running offline."
            ) from exc

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", {}) or {}
        normalized = {int(idx): str(lbl).lower() for idx, lbl in id2label.items()}
        neg_idx = next((i for i, l in normalized.items() if "neg" in l), 0)
        neu_idx = next((i for i, l in normalized.items() if "neu" in l), 1)
        pos_idx = next((i for i, l in normalized.items() if "pos" in l), 2)
        self._label_indices = {
            "negative": neg_idx,
            "neutral": neu_idx,
            "positive": pos_idx,
        }

    def score_texts(self, texts: Sequence[str]) -> list[dict[str, float | str]]:
        """Score a sequence of texts and return per-message RoBERTa sentiment dicts."""
        self._load_model()
        import torch

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None
        assert self._label_indices is not None

        neg_i = self._label_indices["negative"]
        neu_i = self._label_indices["neutral"]
        pos_i = self._label_indices["positive"]
        labels_order = ("negative", "neutral", "positive")

        results: list[dict[str, float | str]] = []
        text_list = [str(t) if t is not None else "" for t in texts]

        with torch.no_grad():
            for start in range(0, len(text_list), self.batch_size):
                batch = text_list[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                logits = self._model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

                for row_probs in probs:
                    p_neg = float(row_probs[neg_i])
                    p_neu = float(row_probs[neu_i])
                    p_pos = float(row_probs[pos_i])
                    ordered = np.array([p_neg, p_neu, p_pos])
                    label = labels_order[int(np.argmax(ordered))]
                    compound = p_pos - p_neg
                    results.append(
                        {
                            config.ROBERTA_NEG_COL: round(p_neg, 4),
                            config.ROBERTA_NEU_COL: round(p_neu, 4),
                            config.ROBERTA_POS_COL: round(p_pos, 4),
                            config.SENTIMENT_LABEL_COL: label,
                            config.SENTIMENT_COMPOUND_COL: round(compound, 4),
                        }
                    )

        return results

    def score_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = config.CLEANED_TEXT_COL,
        force_rescore: bool = False,
    ) -> tuple[pd.DataFrame, bool]:
        """Ensure DataFrame has sentiment columns; skip model inference if already scored.

        Returns `(scored_df, ran_inference)`.
        """
        out = df.copy()
        if not force_rescore and has_sentiment_columns(out):
            return out, False

        active_col = text_col if text_col in out.columns else config.TEXT_COL
        scored_rows = self.score_texts(out[active_col].astype(str).tolist())
        scored_df = pd.DataFrame(scored_rows, index=out.index)
        for col in config.SENTIMENT_COLS:
            out[col] = scored_df[col]
        return out, True
