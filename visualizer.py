"""Monochrome (black, white, and neutral grayscale) visualizations for legal/court review."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

_DAYS_ORDER: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_SENTIMENT_ORDER: tuple[str, ...] = ("negative", "neutral", "positive")
_SENTIMENT_SHADES: dict[str, str] = {
    "negative": "#1A1A1A",
    "neutral": "#8C8C8C",
    "positive": "#D9D9D9",
}
_PARENT_HATCHES: tuple[str, ...] = ("", "///", "...", "xxx")


def _apply_monochrome_axes_style(ax: plt.Axes, title: str) -> None:
    """Apply clean, high-contrast black/white/gray styling to a Matplotlib Axes."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#1A1A1A", labelsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#111111", pad=12, loc="left")


def _empty_figure(title: str, message: str = "No data available.") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor="#FFFFFF")
    _apply_monochrome_axes_style(ax, title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color="#666666",
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def plot_category_distribution_by_parent(
    df: pd.DataFrame,
    category_col: str = config.PRED_CAT_1_COL,
    parent_col: str = config.PARENT_COL,
) -> plt.Figure:
    """Horizontal grouped grayscale bar chart of primary topics by parent."""
    title = "Primary Communication Topics by Parent"
    if df.empty or category_col not in df.columns or parent_col not in df.columns:
        return _empty_figure(title)

    counts = pd.crosstab(df[category_col].astype(str), df[parent_col].astype(str))
    if counts.empty:
        return _empty_figure(title)

    # Sort by total descending, pinning Hostility at the top of the chart
    totals = counts.sum(axis=1)
    ordered = sorted(
        counts.index.tolist(),
        key=lambda lbl: (0 if lbl == config.HOSTILITY_LABEL else 1, -int(totals[lbl]), lbl),
    )
    # Reverse so highest-priority item appears at top of horizontal bar plot
    ordered = list(reversed(ordered))
    counts = counts.loc[ordered]

    parents = config.sort_parent_labels(list(counts.columns))
    counts = counts[parents]
    n_parents = len(parents)
    y = np.arange(len(ordered))
    bar_height = 0.72 / max(1, n_parents)

    fig, ax = plt.subplots(
        figsize=(8.0, max(4.2, 0.58 * len(ordered) + 1.4)), facecolor="#FFFFFF"
    )
    _apply_monochrome_axes_style(ax, title)

    shades = config.MONOCHROME_PALETTE
    for i, parent in enumerate(parents):
        offset = (i - (n_parents - 1) / 2.0) * bar_height
        vals = counts[parent].to_numpy()
        bars = ax.barh(
            y + offset,
            vals,
            height=bar_height * 0.92,
            label=parent,
            color=shades[i % len(shades)],
            edgecolor="#111111",
            linewidth=0.7,
            hatch=_PARENT_HATCHES[i % len(_PARENT_HATCHES)],
        )
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(
                    bar.get_width() + 0.35,
                    bar.get_y() + bar.get_height() / 2.0,
                    str(int(val)),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color="#111111",
                )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered, fontsize=9.5, color="#111111")
    ax.set_xlabel("Message Count", fontsize=9.5, color="#222222")
    ax.xaxis.grid(True, linestyle="--", linewidth=0.5, color="#DCDCDC")
    ax.set_axisbelow(True)
    max_val = int(counts.to_numpy().max()) if counts.size else 1
    ax.set_xlim(0, max_val * 1.18 + 1)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=9)
    fig.tight_layout()
    return fig


def plot_parent_category_heatmap(
    df: pd.DataFrame,
    primary_col: str = config.PRED_CAT_1_COL,
    secondary_col: str = config.PRED_CAT_2_COL,
    parent_col: str = config.PARENT_COL,
) -> plt.Figure:
    """Grayscale heatmap of Parent x Topic counts across primary & active secondary labels."""
    title = "Topic Frequency Heatmap (Primary + Secondary Labels)"
    if df.empty or primary_col not in df.columns or parent_col not in df.columns:
        return _empty_figure(title)

    records: list[tuple[str, str]] = []
    for _, row in df.iterrows():
        parent = str(row[parent_col]).strip()
        p1 = str(row[primary_col]).strip()
        if p1 and p1 not in (config.UNCLASSIFIED_LABEL, "nan"):
            records.append((parent, p1))
        if secondary_col in df.columns:
            p2 = str(row[secondary_col]).strip()
            if p2 and p2 not in (config.NO_SECONDARY_LABEL, config.UNCLASSIFIED_LABEL, "nan"):
                records.append((parent, p2))

    if not records:
        return _empty_figure(title)

    long_df = pd.DataFrame(records, columns=["parent", "topic"])
    matrix = pd.crosstab(long_df["topic"], long_df["parent"])

    totals = matrix.sum(axis=1)
    ordered_topics = sorted(
        matrix.index.tolist(),
        key=lambda lbl: (0 if lbl == config.HOSTILITY_LABEL else 1, -int(totals[lbl]), lbl),
    )
    ordered_parents = config.sort_parent_labels(list(matrix.columns))
    matrix = matrix.loc[ordered_topics, ordered_parents]
    values = matrix.to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(7.5, max(4.0, 0.52 * len(ordered_topics) + 1.4)), facecolor="#FFFFFF"
    )
    _apply_monochrome_axes_style(ax, title)
    im = ax.imshow(values, cmap="Greys", aspect="auto", vmin=0)

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, fontsize=9.5, color="#111111")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=9.5, color="#111111")

    vmax = float(values.max()) if values.size else 1.0
    threshold = vmax * 0.55 if vmax > 0 else 1.0
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            val = int(values[r, c])
            txt_color = "#FFFFFF" if values[r, c] >= threshold else "#111111"
            ax.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if val > 0 else "normal",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors="#222222")
    cbar.set_label("Tag Count", fontsize=9, color="#222222")
    fig.tight_layout()
    return fig


def plot_sentiment_by_parent(
    df: pd.DataFrame,
    sentiment_col: str = config.SENTIMENT_LABEL_COL,
    compound_col: str = config.SENTIMENT_COMPOUND_COL,
    parent_col: str = config.PARENT_COL,
) -> plt.Figure:
    """Stacked grayscale bar chart of sentiment tone proportions by parent."""
    title = "Sentiment Tone Distribution by Parent"
    if df.empty or sentiment_col not in df.columns or parent_col not in df.columns:
        return _empty_figure(title, "Sentiment scores not available.")

    counts = pd.crosstab(df[parent_col].astype(str), df[sentiment_col].astype(str).str.lower())
    for label in _SENTIMENT_ORDER:
        if label not in counts.columns:
            counts[label] = 0
    parents = config.sort_parent_labels(list(counts.index))
    counts = counts.loc[parents, list(_SENTIMENT_ORDER)]
    totals = counts.sum(axis=1).replace(0, 1)
    pcts = counts.div(totals, axis=0) * 100.0

    x = np.arange(len(parents))

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#FFFFFF")
    _apply_monochrome_axes_style(ax, title)

    bottom = np.zeros(len(parents))
    for label in _SENTIMENT_ORDER:
        vals = pcts[label].to_numpy()
        raw_vals = counts[label].to_numpy()
        ax.bar(
            x,
            vals,
            width=0.5,
            bottom=bottom,
            label=label.capitalize(),
            color=_SENTIMENT_SHADES[label],
            edgecolor="#111111",
            linewidth=0.7,
        )
        for idx_p, (pct_v, raw_v) in enumerate(zip(vals, raw_vals)):
            if pct_v >= 9.0:
                txt_color = "#FFFFFF" if label == "negative" else "#111111"
                ax.text(
                    x[idx_p],
                    bottom[idx_p] + pct_v / 2.0,
                    f"{pct_v:.0f}%\n(n={int(raw_v)})",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=txt_color,
                    fontweight="bold",
                )
        bottom += vals

    if compound_col in df.columns:
        means = df.groupby(parent_col)[compound_col].mean()
        xlabels = [
            f"{p}\n(avg tone: {means.get(p, 0.0):+.2f})" for p in parents
        ]
    else:
        xlabels = parents

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.5, color="#111111")
    ax.set_ylabel("Share of Messages (%)", fontsize=9.5, color="#222222")
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#DCDCDC")
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper right",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fontsize=8.5,
    )
    fig.tight_layout()
    return fig


def plot_sentiment_timeline(
    df: pd.DataFrame,
    date_col: str = config.DATE_COL,
    compound_col: str = config.SENTIMENT_COMPOUND_COL,
    parent_col: str = config.PARENT_COL,
) -> plt.Figure:
    """Chronological grayscale line chart of average daily sentiment tone per parent."""
    title = "Sentiment Tone Over Time by Parent"
    if (
        df.empty
        or date_col not in df.columns
        or compound_col not in df.columns
        or parent_col not in df.columns
        or df[date_col].isna().all()
    ):
        return _empty_figure(title, "Timestamp or sentiment data not available.")

    work = df[[date_col, parent_col, compound_col]].dropna().copy()
    work["parsed_date"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["parsed_date"])
    if work.empty:
        return _empty_figure(title, "No valid message dates found.")

    grouped = (
        work.groupby(["parsed_date", parent_col])[compound_col]
        .mean()
        .unstack(parent_col)
        .sort_index()
    )
    ordered_parents = config.sort_parent_labels(list(grouped.columns))
    grouped = grouped[ordered_parents]

    fig, ax = plt.subplots(figsize=(8.0, 4.0), facecolor="#FFFFFF")
    _apply_monochrome_axes_style(ax, title)

    ax.axhline(0.0, color="#999999", linestyle=":", linewidth=1.0)
    styles = [
        ("#111111", "-", "o"),
        ("#666666", "--", "s"),
        ("#999999", "-.", "^"),
        ("#333333", ":", "D"),
    ]
    for i, parent in enumerate(ordered_parents):
        color, linestyle, marker = styles[i % len(styles)]
        series = grouped[parent].dropna()
        ax.plot(
            series.index,
            series.values,
            label=str(parent),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5.5,
            linewidth=1.8,
        )

    ax.set_ylabel("Mean Sentiment Score (-1 to +1)", fontsize=9.5, color="#222222")
    ax.set_ylim(-1.1, 1.1)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#E0E0E0")
    ax.set_axisbelow(True)
    fig.autofmt_xdate(rotation=30)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=9)
    fig.tight_layout()
    return fig


def plot_activity_heatmap(
    df: pd.DataFrame,
    day_col: str = config.DAY_NAME_COL,
    hour_col: str = config.HOUR_COL,
    parent_name: str | None = None,
    shared_vmax: float | None = None,
) -> plt.Figure:
    """Grayscale Day-of-Week x Hour-of-Day communication volume heatmap (overall or per parent)."""
    title = (
        f"Communication Timing — {parent_name} (Day of Week x Hour UTC)"
        if parent_name
        else "Communication Timing Heatmap (Day of Week x Hour UTC)"
    )
    if (
        df.empty
        or day_col not in df.columns
        or hour_col not in df.columns
        or df[day_col].isna().all()
        or df[hour_col].isna().all()
    ):
        return _empty_figure(title, "Temporal data not available.")

    work = df[[day_col, hour_col]].dropna().copy()
    work[hour_col] = pd.to_numeric(work[hour_col], errors="coerce")
    work = work.dropna(subset=[hour_col])
    work[hour_col] = work[hour_col].astype(int)
    if work.empty:
        return _empty_figure(title, "Temporal data not available.")

    grid = pd.crosstab(work[day_col], work[hour_col]).reindex(
        index=list(_DAYS_ORDER), columns=list(range(24)), fill_value=0
    )
    values = grid.to_numpy(dtype=float)

    vmax = (
        float(shared_vmax)
        if shared_vmax is not None and shared_vmax > 0
        else max(1.0, float(values.max()) if values.size else 1.0)
    )

    fig, ax = plt.subplots(figsize=(9.2, 3.6), facecolor="#FFFFFF")
    _apply_monochrome_axes_style(ax, title)
    im = ax.imshow(values, cmap="Greys", aspect="auto", vmin=0, vmax=vmax)

    ax.set_xticks(np.arange(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=8.5, color="#111111")
    ax.set_yticks(np.arange(len(_DAYS_ORDER)))
    ax.set_yticklabels(_DAYS_ORDER, fontsize=9, color="#111111")
    ax.set_xlabel("Hour of Day (UTC)", fontsize=9.5, color="#222222")

    threshold = vmax * 0.55
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            val = int(values[r, c])
            if val > 0:
                txt_color = "#FFFFFF" if values[r, c] >= threshold else "#111111"
                ax.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=txt_color,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors="#222222")
    cbar.set_label("Messages", fontsize=8.5, color="#222222")
    fig.tight_layout()
    return fig


def plot_activity_heatmaps_by_parent(
    df: pd.DataFrame,
    parent_col: str = config.PARENT_COL,
    day_col: str = config.DAY_NAME_COL,
    hour_col: str = config.HOUR_COL,
) -> dict[str, plt.Figure]:
    """Generate one Day-of-Week x Hour-of-Day timing heatmap per parent on a shared scale."""
    if df.empty or parent_col not in df.columns:
        return {
            "Parent A": _empty_figure(
                "Communication Timing — Parent A (Day of Week x Hour UTC)",
                "No data available.",
            ),
            "Parent B": _empty_figure(
                "Communication Timing — Parent B (Day of Week x Hour UTC)",
                "No data available.",
            ),
        }

    parents = config.sort_parent_labels(df[parent_col].astype(str).unique().tolist())

    # Compute a shared max cell value across all parents so shading is directly comparable
    shared_vmax = 1.0
    if day_col in df.columns and hour_col in df.columns:
        for parent in parents:
            sub = df[df[parent_col].astype(str) == parent][[day_col, hour_col]].dropna().copy()
            if sub.empty:
                continue
            sub[hour_col] = pd.to_numeric(sub[hour_col], errors="coerce")
            sub = sub.dropna(subset=[hour_col])
            if sub.empty:
                continue
            grid = pd.crosstab(sub[day_col], sub[hour_col].astype(int))
            if grid.size:
                shared_vmax = max(shared_vmax, float(grid.to_numpy().max()))

    heatmaps: dict[str, plt.Figure] = {}
    for parent in parents:
        subset = df[df[parent_col].astype(str) == parent]
        heatmaps[parent] = plot_activity_heatmap(
            subset,
            day_col=day_col,
            hour_col=hour_col,
            parent_name=parent,
            shared_vmax=shared_vmax,
        )
    return heatmaps


def generate_all_charts(df: pd.DataFrame) -> dict[str, plt.Figure]:
    """Generate the complete suite of court-ready monochrome figures (including per-parent timing heatmaps)."""
    parent_heatmaps = plot_activity_heatmaps_by_parent(df)
    ordered_parents = list(parent_heatmaps.keys())

    # Expose deterministic slots for Parent A and Parent B in the UI while retaining all parents
    parent_a_fig = parent_heatmaps.get(
        "Parent A",
        parent_heatmaps[ordered_parents[0]]
        if len(ordered_parents) >= 1
        else _empty_figure("Communication Timing — Parent A (Day of Week x Hour UTC)"),
    )
    parent_b_fig = parent_heatmaps.get(
        "Parent B",
        parent_heatmaps[ordered_parents[1]]
        if len(ordered_parents) >= 2
        else _empty_figure(
            "Communication Timing — Parent B (Day of Week x Hour UTC)",
            "No messages recorded for Parent B.",
        ),
    )

    charts: dict[str, plt.Figure] = {
        "category_by_parent": plot_category_distribution_by_parent(df),
        "parent_category_heatmap": plot_parent_category_heatmap(df),
        "sentiment_by_parent": plot_sentiment_by_parent(df),
        "sentiment_timeline": plot_sentiment_timeline(df),
        "activity_heatmap_parent_a": parent_a_fig,
        "activity_heatmap_parent_b": parent_b_fig,
    }

    # Include any additional parents (e.g., Parent C) for PDF export completeness
    for parent_lbl, fig in parent_heatmaps.items():
        if parent_lbl not in ("Parent A", "Parent B"):
            safe_key = f"activity_heatmap_{parent_lbl.lower().replace(' ', '_')}"
            charts[safe_key] = fig

    return charts


def export_visualizations_pdf(
    charts: dict[str, plt.Figure],
    output_path: str | "os.PathLike[str]" = config.OUTPUT_VISUALIZATIONS_PDF,
    dataset_name: str = "",
    df: pd.DataFrame | None = None,
) -> "Path":
    """Save all monochrome visualizations into a single printable PDF report in outputs/.

    Includes a crisp neutral header/summary cover page (descriptive counts only, no model
    validation metrics) followed by each visualization on a clean printable page.
    """
    from datetime import datetime, timezone
    from pathlib import Path
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure_list = [fig for fig in charts.values() if fig is not None]
    total_pages = len(figure_list) + 1  # Cover page + 1 page per chart

    with PdfPages(str(path)) as pdf:
        # Page 1: Clean monochrome cover & descriptive participant summary
        cover = plt.figure(figsize=(8.5, 11.0), facecolor="#FFFFFF")
        ax = cover.add_axes([0.08, 0.08, 0.84, 0.84])
        ax.axis("off")

        ax.text(
            0.0,
            0.94,
            "ParentBridges AI: Co-Parenting Communication Analysis",
            fontsize=18,
            fontweight="bold",
            color="#111111",
            transform=ax.transAxes,
        )
        ax.text(
            0.0,
            0.905,
            "Visualizations & Communication Pattern Report (Local Offline Export)",
            fontsize=11,
            color="#525252",
            transform=ax.transAxes,
        )
        ax.plot([0.0, 1.0], [0.885, 0.885], color="#111111", linewidth=1.2, transform=ax.transAxes)

        generated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        meta_y = 0.83
        meta_rows = [
            f"Source Export:   {dataset_name or 'N/A'}",
            f"Generated:       {generated_str}",
            f"Total Charts:    {len(figure_list)}",
        ]
        if df is not None and not df.empty:
            total_msgs = len(df)
            hostile_cnt = (
                int((df[config.PRED_CAT_1_COL] == config.HOSTILITY_LABEL).sum())
                if config.PRED_CAT_1_COL in df.columns
                else 0
            )
            meta_rows.append(f"Total Messages:  {total_msgs}")
            meta_rows.append(f"Hostility Flags: {hostile_cnt}")

        for line in meta_rows:
            ax.text(
                0.0,
                meta_y,
                line,
                fontsize=10,
                family="monospace",
                color="#111111",
                transform=ax.transAxes,
            )
            meta_y -= 0.032

        # Descriptive participant table on cover page (strictly zero validation metrics)
        if df is not None and not df.empty and config.PARENT_COL in df.columns:
            ax.text(
                0.0,
                meta_y - 0.04,
                "Participant Overview",
                fontsize=12,
                fontweight="bold",
                color="#111111",
                transform=ax.transAxes,
            )
            ordered_parents = config.sort_parent_labels(
                df[config.PARENT_COL].astype(str).unique().tolist()
            )
            table_rows = [["Parent", "Messages", "Hostility Flagged", "Negative Tone", "Mean Sentiment"]]
            for parent in ordered_parents:
                grp = df[df[config.PARENT_COL].astype(str) == parent]
                n = len(grp)
                h = (
                    int((grp[config.PRED_CAT_1_COL] == config.HOSTILITY_LABEL).sum())
                    if config.PRED_CAT_1_COL in grp.columns
                    else 0
                )
                h_str = f"{h} ({(h / n) * 100:.1f}%)" if n else "0 (0.0%)"
                if config.SENTIMENT_LABEL_COL in grp.columns:
                    neg = int((grp[config.SENTIMENT_LABEL_COL].astype(str).str.lower() == "negative").sum())
                    neg_str = f"{(neg / n) * 100:.1f}%" if n else "0.0%"
                else:
                    neg_str = "N/A"
                avg_str = (
                    f"{float(grp[config.SENTIMENT_COMPOUND_COL].mean()):+.2f}"
                    if config.SENTIMENT_COMPOUND_COL in grp.columns
                    else "N/A"
                )
                table_rows.append([parent, str(n), h_str, neg_str, avg_str])

            tbl = ax.table(
                cellText=table_rows[1:],
                colLabels=table_rows[0],
                loc="upper left",
                cellLoc="left",
                colLoc="left",
                bbox=[0.0, max(0.32, meta_y - 0.08 - 0.055 * (len(table_rows))), 1.0, 0.05 * len(table_rows)],
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9.5)
            for (r, _c), cell in tbl.get_celld().items():
                cell.set_edgecolor("#CCCCCC")
                cell.set_linewidth(0.6)
                if r == 0:
                    cell.set_facecolor("#F2F2F2")
                    cell.set_text_props(weight="bold", color="#111111")
                else:
                    cell.set_facecolor("#FFFFFF")
                    cell.set_text_props(color="#111111")

        ax.text(
            0.0,
            0.22,
            "Included Visualizations",
            fontsize=11,
            fontweight="bold",
            color="#111111",
            transform=ax.transAxes,
        )
        chart_titles = [
            "1. Primary Communication Topics by Parent",
            "2. Topic Frequency Heatmap (Primary + Secondary Labels)",
            "3. Sentiment Tone Distribution by Parent",
            "4. Sentiment Tone Over Time by Parent",
            "5. Communication Timing Heatmap — Parent A (Day of Week x Hour UTC)",
            "6. Communication Timing Heatmap — Parent B (Day of Week x Hour UTC)",
        ]
        y_list = 0.185
        for item in chart_titles:
            ax.text(0.02, y_list, item, fontsize=9.5, color="#333333", transform=ax.transAxes)
            y_list -= 0.026

        ax.text(
            1.0,
            -0.02,
            f"Page 1 of {total_pages}",
            fontsize=8.5,
            color="#666666",
            ha="right",
            transform=ax.transAxes,
        )
        pdf.savefig(cover, facecolor="#FFFFFF")
        plt.close(cover)

        # Chart pages (landscape-friendly crisp vector rendering)
        for page_idx, fig in enumerate(figure_list, start=2):
            footer = fig.text(
                0.98,
                0.01,
                f"Page {page_idx} of {total_pages}",
                fontsize=8,
                color="#666666",
                ha="right",
                va="bottom",
            )
            pdf.savefig(fig, facecolor="#FFFFFF", dpi=200, bbox_inches="tight", pad_inches=0.35)
            footer.remove()

    return path

