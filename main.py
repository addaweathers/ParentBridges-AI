"""Primary entry point and monochrome Gradio UI orchestrator for local co-parenting NLP analysis.

All processing logic resides in dedicated single-responsibility modules:
- parser.py          : .pdf/.csv/.txt ingestion, coordinate-aware PDF extraction, cleaning,
                       deterministic Parent A/B attribution, & child/PII redaction
- sentiment.py       : Local RoBERTa sentiment scoring
- categorizer.py     : Local BGE multi-label classification & Hostility priority override
- explainability.py  : Clause matching & LOO perturbation attribution + Markdown export
- visualizer.py      : Monochrome/grayscale court-ready charts, per-parent timing heatmaps,
                       & printable multi-page PDF export
- evaluator.py       : Two-label ground-truth validation & Markdown metric exporter
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

import config

# Enforce local-only / zero-telemetry settings before initializing ML or UI components
config.configure_local_environment()

import categorizer
import evaluator
import explainability
import parser as msg_parser
import sentiment
import visualizer

# Cached local model wrappers (loaded lazily on first inference)
_SENTIMENT_ANALYZER = sentiment.LocalSentimentAnalyzer()
_TOPIC_CATEGORIZER = categorizer.TopicCategorizer()

# Strict black, white, and neutral grayscale CSS overrides for legal/professional review
MONOCHROME_CSS = """
:root, .dark, body, .gradio-container {
    --body-background-fill: #FFFFFF !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #F7F7F7 !important;
    --border-color-primary: #D4D4D4 !important;
    --border-color-accent: #111111 !important;
    --body-text-color: #111111 !important;
    --body-text-color-subdued: #525252 !important;
    --color-accent: #111111 !important;
    --color-accent-soft: #E5E5E5 !important;
    --button-primary-background-fill: #111111 !important;
    --button-primary-background-fill-hover: #2E2E2E !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-primary-border-color: #111111 !important;
    --button-secondary-background-fill: #F5F5F5 !important;
    --button-secondary-background-fill-hover: #E5E5E5 !important;
    --button-secondary-text-color: #111111 !important;
    --button-secondary-border-color: #C4C4C4 !important;
    --checkbox-background-color-selected: #111111 !important;
    --checkbox-border-color-selected: #111111 !important;
    --slider-color: #111111 !important;
    --link-text-color: #111111 !important;
    --shadow-drop: none !important;
    --shadow-drop-lg: none !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    background: #FFFFFF !important;
    color: #111111 !important;
}

.app-header {
    border-bottom: 1px solid #111111;
    padding-bottom: 12px;
    margin-bottom: 16px;
}

.app-header h1 {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
    color: #111111 !important;
    margin: 0 0 4px 0 !important;
}

.app-header p {
    font-size: 0.9rem !important;
    color: #525252 !important;
    margin: 0 !important;
}

.status-banner {
    background: #F7F7F7 !important;
    border: 1px solid #D4D4D4 !important;
    padding: 10px 14px !important;
    font-size: 0.9rem !important;
    color: #111111 !important;
}

button.selected, .tab-nav button.selected {
    border-bottom: 2px solid #111111 !important;
    color: #111111 !important;
    font-weight: 600 !important;
}

input[type="range"] {
    accent-color: #111111 !important;
}

input[type="checkbox"], input[type="radio"] {
    accent-color: #111111 !important;
}

footer {
    display: none !important;
}
"""


def build_monochrome_theme() -> gr.themes.ThemeClass:
    """Create a strict neutral grayscale Gradio theme using local system fonts only."""
    return gr.themes.Monochrome(
        primary_hue="neutral",
        secondary_hue="neutral",
        neutral_hue="neutral",
        radius_size="sm",
        spacing_size="md",
        font=("system-ui", "-apple-system", "Segoe UI", "Helvetica", "Arial", "sans-serif"),
        font_mono=("ui-monospace", "SFMono-Regular", "Consolas", "monospace"),
    )


def build_parent_overview_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize descriptive communication volume, Hostility counts, and tone per parent.

    Strictly descriptive (no model accuracy or technical evaluation readouts).
    """
    rows: list[dict[str, Any]] = []
    ordered_parents = config.sort_parent_labels(
        df[config.PARENT_COL].astype(str).unique().tolist()
    )
    for parent in ordered_parents:
        group = df[df[config.PARENT_COL].astype(str) == parent]
        total = len(group)
        hostile = int((group[config.PRED_CAT_1_COL] == config.HOSTILITY_LABEL).sum())
        hostile_pct = f"{(hostile / total) * 100:.1f}%" if total else "0.0%"

        if config.SENTIMENT_LABEL_COL in group.columns:
            neg_count = int(
                (group[config.SENTIMENT_LABEL_COL].astype(str).str.lower() == "negative").sum()
            )
            neg_pct = f"{(neg_count / total) * 100:.1f}%" if total else "0.0%"
        else:
            neg_pct = "N/A"

        if config.SENTIMENT_COMPOUND_COL in group.columns:
            avg_tone = f"{float(group[config.SENTIMENT_COMPOUND_COL].mean()):+.2f}"
        else:
            avg_tone = "N/A"

        rows.append(
            {
                "Parent": str(parent),
                "Messages": total,
                "Hostility Flagged": f"{hostile} ({hostile_pct})",
                "Negative Tone": neg_pct,
                "Mean Sentiment": avg_tone,
            }
        )
    return pd.DataFrame(rows)


def format_review_table(
    df: pd.DataFrame,
    parent_filter: str = "All",
    topic_filter: str = "All",
    sentiment_filter: str = "All",
    hostility_only: bool = False,
) -> pd.DataFrame:
    """Filter analyzed messages into a clean, readable review table."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "Date",
                "Parent",
                "Primary Topic",
                "Secondary Topic",
                "Tone",
                "Hostility Override",
                "Message",
                "Attribution",
            ]
        )

    view = df.copy()
    if parent_filter and parent_filter != "All":
        view = view[view[config.PARENT_COL].astype(str) == parent_filter]
    if hostility_only:
        view = view[view[config.PRED_CAT_1_COL].astype(str) == config.HOSTILITY_LABEL]
    elif topic_filter and topic_filter != "All":
        view = view[
            (view[config.PRED_CAT_1_COL].astype(str) == topic_filter)
            | (view[config.PRED_CAT_2_COL].astype(str) == topic_filter)
        ]
    if sentiment_filter and sentiment_filter != "All" and config.SENTIMENT_LABEL_COL in view.columns:
        view = view[
            view[config.SENTIMENT_LABEL_COL].astype(str).str.lower()
            == sentiment_filter.lower()
        ]

    display = pd.DataFrame(
        {
            "Date": view[config.DATE_COL].fillna("") if config.DATE_COL in view.columns else "",
            "Parent": view[config.PARENT_COL],
            "Primary Topic": view[config.PRED_CAT_1_COL],
            "Secondary Topic": view[config.PRED_CAT_2_COL],
            "Tone": (
                view[config.SENTIMENT_LABEL_COL].astype(str).str.capitalize()
                if config.SENTIMENT_LABEL_COL in view.columns
                else ""
            ),
            "Hostility Override": view[config.HOSTILITY_OVERRIDE_COL].map(
                {True: "Yes", False: "No"}
            ),
            "Message": view[config.TEXT_COL],
            "Attribution": (
                view[config.PRED_CAT_1_EXP_COL]
                if config.PRED_CAT_1_EXP_COL in view.columns
                else ""
            ),
        }
    )
    return display.reset_index(drop=True)


def run_analysis_pipeline(
    input_path: Path | str,
    categories_path: Path | str = config.DEFAULT_CATEGORIES_PATH,
    output_dir: Path | str = config.OUTPUTS_DIR,
    use_few_shot_cv: bool = False,
    hostility_threshold: float = config.HOSTILITY_THRESHOLD,
    anonymize_parents: bool = True,
    parent_a_name: str = "",
    parent_b_name: str = "",
    child_names: str = "",
    redact_pii: bool = False,
    custom_redact_names: str = "",
    force_rescore_sentiment: bool = False,
    calculate_metrics: bool = False,
    run_explainability: bool = True,
    generate_charts: bool = True,
    export_charts_pdf: bool = True,
) -> dict[str, Any]:
    """Execute the end-to-end local NLP pipeline by delegating to single-responsibility modules."""
    out_dir = config.ensure_outputs_dir(output_dir)
    dataset_name = Path(input_path).name

    # 1. Load category definitions & ingest messages (.pdf, .csv, or .txt)
    categories, clean_labels, category_definitions = msg_parser.load_categories(
        categories_path
    )
    df, parent_mapping = msg_parser.ingest_messages(
        file_path=input_path,
        anonymize=anonymize_parents,
        parent_a_name=parent_a_name or None,
        parent_b_name=parent_b_name or None,
        child_names=child_names or None,
        redact_pii_flag=redact_pii,
        custom_redact_names=custom_redact_names or None,
    )

    # 2. Local RoBERTa sentiment scoring (reuses existing scores unless forced)
    df, _ran_sentiment = _SENTIMENT_ANALYZER.score_dataframe(
        df, force_rescore=force_rescore_sentiment
    )

    # 3. Local BGE multi-label categorization + deterministic Hostility priority override
    df, msg_embeddings, mode_name, _target_labels = (
        _TOPIC_CATEGORIZER.categorize_dataframe(
            df=df,
            clean_labels=clean_labels,
            category_definitions=category_definitions,
            use_few_shot_cv=use_few_shot_cv,
            hostility_threshold=hostility_threshold,
        )
    )

    # 4. Explainability attribution & Markdown export
    explainability_md_path: Path | None = None
    if run_explainability:
        explanations, structured_records = explainability.explain_predictions(
            messages=df[config.TEXT_COL].astype(str).tolist(),
            msg_embeddings=msg_embeddings,
            pred_cat_1_list=df[config.PRED_CAT_1_COL].tolist(),
            pred_cat_1_scores=df[config.PRED_CAT_1_SCORE_COL].tolist(),
            categories=categories,
            clean_labels=clean_labels,
            embedder=_TOPIC_CATEGORIZER.embedder,
            hostility_overrides=df[config.HOSTILITY_OVERRIDE_COL].tolist(),
        )
        df[config.PRED_CAT_1_EXP_COL] = explanations
        explainability_md_path = explainability.export_explainability_markdown(
            structured_records=structured_records,
            explanations=explanations,
            dataset_name=dataset_name,
            mode_name=mode_name,
            output_path=out_dir / config.OUTPUT_EXPLAINABILITY_MD.name,
        )
    else:
        df[config.PRED_CAT_1_EXP_COL] = ""

    # 5. Conditional offline evaluation Markdown export (only when explicitly enabled)
    evaluation_md_path, _metrics, evaluation_notice = evaluator.run_optional_evaluation(
        df=df,
        calculate_metrics=bool(calculate_metrics),
        output_path=out_dir / config.OUTPUT_EVALUATION_MD.name,
        mode_name=mode_name,
        dataset_name=dataset_name,
        hostility_threshold=hostility_threshold,
    )

    # 6. Export categorized CSV & descriptive summary Markdown
    categorized_csv_path = out_dir / config.OUTPUT_CATEGORIZED_CSV.name
    df.to_csv(categorized_csv_path, index=False)

    summary_md_path = evaluator.export_message_summary_markdown(
        df=df,
        clean_labels=clean_labels,
        dataset_name=dataset_name,
        output_path=out_dir / config.OUTPUT_SUMMARY_MD.name,
        evaluation_note=evaluation_notice,
    )

    # 7. Generate court-ready monochrome visualizations & save printable PDF in outputs/
    charts = visualizer.generate_all_charts(df) if generate_charts else {}
    visualizations_pdf_path: Path | None = None
    if charts and export_charts_pdf:
        visualizations_pdf_path = visualizer.export_visualizations_pdf(
            charts=charts,
            output_path=out_dir / config.OUTPUT_VISUALIZATIONS_PDF.name,
            dataset_name=dataset_name,
            df=df,
        )

    return {
        "df": df,
        "parent_mapping": parent_mapping,
        "clean_labels": clean_labels,
        "charts": charts,
        "categorized_csv": categorized_csv_path,
        "summary_md": summary_md_path,
        "explainability_md": explainability_md_path,
        "evaluation_md": evaluation_md_path,
        "evaluation_notice": evaluation_notice,
        "visualizations_pdf": visualizations_pdf_path,
    }


def _resolve_uploaded_path(uploaded_file: Any) -> Path | None:
    """Safely extract a filesystem Path from a Gradio File component value."""
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, (str, Path)):
        raw = str(uploaded_file).strip()
        return Path(raw) if raw else None
    if isinstance(uploaded_file, dict):
        raw = str(uploaded_file.get("path") or uploaded_file.get("name") or "").strip()
        return Path(raw) if raw else None
    name_attr = getattr(uploaded_file, "name", None)
    if name_attr:
        raw = str(name_attr).strip()
        return Path(raw) if raw else None
    return None


def _handle_ui_run(
    uploaded_file: Any,
    use_default_dataset: bool,
    parent_a_name: str,
    parent_b_name: str,
    child_names: str,
    classification_mode: str,
    hostility_threshold: float,
    anonymize_parents: bool,
    redact_pii: bool,
    custom_redact_names: str,
    force_rescore_sentiment: bool,
    calculate_metrics: bool,
):
    """Gradio event handler wiring UI controls to the modular pipeline."""
    plt.close("all")

    resolved_upload = _resolve_uploaded_path(uploaded_file)
    if resolved_upload is not None:
        # Always prioritize an explicitly uploaded file (.pdf, .csv, or .txt)
        input_path = resolved_upload
    elif use_default_dataset and config.DEFAULT_DATA_PATH.exists():
        input_path = config.DEFAULT_DATA_PATH
    else:
        raise gr.Error(
            "Please upload a .pdf, .csv, or .txt co-parenting message export, "
            "or check 'Use sample local dataset (categorized_messages.csv)'."
        )

    use_few_shot = classification_mode == "Few-Shot Cross-Validated"
    try:
        result = run_analysis_pipeline(
            input_path=input_path,
            use_few_shot_cv=use_few_shot,
            hostility_threshold=float(hostility_threshold),
            anonymize_parents=bool(anonymize_parents),
            parent_a_name=parent_a_name or "",
            parent_b_name=parent_b_name or "",
            child_names=child_names or "",
            redact_pii=bool(redact_pii),
            custom_redact_names=custom_redact_names or "",
            force_rescore_sentiment=bool(force_rescore_sentiment),
            calculate_metrics=bool(calculate_metrics),
            run_explainability=True,
            generate_charts=True,
            export_charts_pdf=True,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    df: pd.DataFrame = result["df"]
    charts: dict[str, plt.Figure] = result["charts"]
    parent_mapping: dict[str, str] = result.get("parent_mapping") or {}

    total_msgs = len(df)
    n_parents = int(df[config.PARENT_COL].nunique())
    hostile_count = int((df[config.PRED_CAT_1_COL] == config.HOSTILITY_LABEL).sum())
    override_count = int(df[config.HOSTILITY_OVERRIDE_COL].sum())

    mapping_pairs = [
        f"{raw} → {canon}"
        for raw, canon in parent_mapping.items()
        if raw.strip().lower() != canon.strip().lower()
    ]
    mapping_note = (
        f" Speaker attribution: {', '.join(mapping_pairs)}."
        if mapping_pairs
        else ""
    )
    child_note = (
        f" Child name(s) redacted as `{config.CHILD_REDACTION_TOKEN}`."
        if (child_names and child_names.strip())
        else ""
    )
    pdf_note = (
        f" Printable charts saved to `{result['visualizations_pdf'].name}`."
        if result["visualizations_pdf"] is not None
        else ""
    )
    eval_notice: str | None = result.get("evaluation_notice")
    if eval_notice:
        eval_note = ""
        notice_block = f"\n\n> **Notice:** {eval_notice}"
    elif result["evaluation_md"] is not None:
        eval_note = f" Validation report saved locally to `{result['evaluation_md'].name}`."
        notice_block = ""
    else:
        eval_note = ""
        notice_block = ""

    status_text = (
        f"**Analysis complete (`{input_path.name}`):** {total_msgs} messages reviewed across {n_parents} "
        f"participants ({hostile_count} flagged as Hostility; {override_count} elevated "
        f"via Hostility priority threshold > {hostility_threshold:.2f})."
        f"{mapping_note}{child_note}{pdf_note} "
        f"Exports written to `{config.OUTPUTS_DIR.name}/`.{eval_note}{notice_block}"
    )

    overview_table = build_parent_overview_table(df)
    review_table = format_review_table(df)

    parents_choices = ["All"] + config.sort_parent_labels(
        df[config.PARENT_COL].astype(str).unique().tolist()
    )
    topics_choices = ["All"] + sorted(
        set(df[config.PRED_CAT_1_COL].astype(str).unique().tolist())
        | (
            set(df[config.PRED_CAT_2_COL].astype(str).unique().tolist())
            - {config.NO_SECONDARY_LABEL}
        )
    )

    export_files = [
        str(p)
        for p in (
            result["visualizations_pdf"],
            result["categorized_csv"],
            result["summary_md"],
            result["explainability_md"],
        )
        if p is not None and Path(p).exists()
    ]

    return (
        df,
        status_text,
        overview_table,
        charts.get("category_by_parent"),
        charts.get("parent_category_heatmap"),
        charts.get("sentiment_by_parent"),
        charts.get("sentiment_timeline"),
        charts.get("activity_heatmap_parent_a"),
        charts.get("activity_heatmap_parent_b"),
        gr.update(choices=parents_choices, value="All"),
        gr.update(choices=topics_choices, value="All"),
        review_table,
        export_files,
    )


def build_interface() -> gr.Blocks:
    """Construct the calm, neutral monochrome Gradio interface (no metrics in UI)."""
    theme = build_monochrome_theme()
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {
        "title": "ParentBridges AI",
        "analytics_enabled": False,
    }
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_params:
        blocks_kwargs["css"] = MONOCHROME_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        analyzed_state = gr.State(value=None)

        gr.HTML(
            """
            <div class="app-header">
                <h1>ParentBridges AI</h1>
                <p>Local-first PDF, CSV, and TXT message analysis with Hostility prioritization and tone visualization. All processing remains on this device.</p>
            </div>
            """
        )

        with gr.Row():
            file_input = gr.File(
                label="Upload Message Export (.pdf, .csv, or .txt)",
                file_types=[".pdf", ".csv", ".txt"],
                type="filepath",
                scale=3,
            )
            with gr.Column(scale=2):
                use_default_chk = gr.Checkbox(
                    label="Use sample local dataset (categorized_messages.csv)",
                    value=False,
                )
                run_btn = gr.Button("Run Analysis", variant="primary")

        # Automatically clear the sample-dataset checkbox when a user uploads a file
        file_input.change(
            fn=lambda f: gr.update(value=False) if f is not None else gr.update(),
            inputs=file_input,
            outputs=use_default_chk,
        )

        with gr.Row():
            parent_a_txt = gr.Textbox(
                label="Parent A Name (optional)",
                placeholder="e.g., Sarah Jenkins, Sarah",
                info="Assigned strictly as Parent A (comma-separated aliases supported).",
            )
            parent_b_txt = gr.Textbox(
                label="Parent B Name (optional)",
                placeholder="e.g., David Jenkins, David",
                info="Assigned strictly as Parent B (comma-separated aliases supported).",
            )
            child_names_txt = gr.Textbox(
                label="Child(ren)'s Name(s) to Redact (optional)",
                placeholder="e.g., Leo, Maya",
                info="Redacted across all messages as [CHILD] (including possessives).",
            )

        with gr.Accordion("Analysis Settings", open=False):
            with gr.Row():
                mode_radio = gr.Radio(
                    choices=["Zero-Shot Semantic", "Few-Shot Cross-Validated"],
                    value="Zero-Shot Semantic",
                    label="Topic Classification Mode",
                )
                hostility_slider = gr.Slider(
                    minimum=0.30,
                    maximum=0.85,
                    step=0.01,
                    value=config.HOSTILITY_THRESHOLD,
                    label="Hostility Priority Override Threshold",
                )
            with gr.Row():
                anonymize_chk = gr.Checkbox(
                    label="Anonymize parent names (Parent A / Parent B)",
                    value=True,
                )
                redact_pii_chk = gr.Checkbox(
                    label="Redact PII (phone numbers, emails, addresses)",
                    value=False,
                )
                rescore_sentiment_chk = gr.Checkbox(
                    label="Force local RoBERTa sentiment re-scoring",
                    value=False,
                )
            with gr.Row():
                calculate_metrics_chk = gr.Checkbox(
                    label="Calculate Performance Metrics (requires ground-truth labels)",
                    value=False,
                )
            redact_names_txt = gr.Textbox(
                label="Additional Third-Party Names to Redact (comma-separated, optional)",
                placeholder="e.g., Mrs. Gable, Dr. Henderson, Coach Dan",
            )

        status_md = gr.Markdown(
            value="Upload a `.pdf`, `.csv`, or `.txt` export (or use the local dataset), optionally enter parent and child names, and click **Run Analysis**.",
            elem_classes=["status-banner"],
        )

        with gr.Tabs():
            with gr.Tab("Communication Overview"):
                overview_df = gr.Dataframe(
                    label="Participant Summary",
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    chart_cat_parent = gr.Plot(label="Primary Topics by Parent")
                    chart_parent_heatmap = gr.Plot(label="Topic Frequency Heatmap")
                with gr.Row():
                    chart_sentiment_parent = gr.Plot(label="Sentiment Tone by Parent")
                    chart_sentiment_time = gr.Plot(label="Sentiment Over Time")
                chart_activity_a = gr.Plot(
                    label="Communication Timing — Parent A (Day of Week x Hour UTC)"
                )
                chart_activity_b = gr.Plot(
                    label="Communication Timing — Parent B (Day of Week x Hour UTC)"
                )

            with gr.Tab("Message Review"):
                with gr.Row():
                    filter_parent = gr.Dropdown(
                        choices=["All"], value="All", label="Parent"
                    )
                    filter_topic = gr.Dropdown(
                        choices=["All"], value="All", label="Topic"
                    )
                    filter_sentiment = gr.Dropdown(
                        choices=["All", "Negative", "Neutral", "Positive"],
                        value="All",
                        label="Tone",
                    )
                    filter_hostility_only = gr.Checkbox(
                        label="Hostility Only", value=False
                    )
                review_df = gr.Dataframe(
                    label="Categorized Messages",
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("Exported Reports"):
                gr.Markdown(
                    "Generated files—including the printable multi-page visualizations "
                    "PDF (`visualizations_report.pdf`)—are stored locally in the "
                    "`outputs/` folder. When **Calculate Performance Metrics** is enabled "
                    "and manual ground-truth labels (`category_1`, `category_2`) are "
                    "present, validation reports are exported separately to "
                    "`outputs/evaluation_metrics.md`."
                )
                export_files_out = gr.Files(label="Local Export Files", interactive=False)

        run_btn.click(
            fn=_handle_ui_run,
            inputs=[
                file_input,
                use_default_chk,
                parent_a_txt,
                parent_b_txt,
                child_names_txt,
                mode_radio,
                hostility_slider,
                anonymize_chk,
                redact_pii_chk,
                redact_names_txt,
                rescore_sentiment_chk,
                calculate_metrics_chk,
            ],
            outputs=[
                analyzed_state,
                status_md,
                overview_df,
                chart_cat_parent,
                chart_parent_heatmap,
                chart_sentiment_parent,
                chart_sentiment_time,
                chart_activity_a,
                chart_activity_b,
                filter_parent,
                filter_topic,
                review_df,
                export_files_out,
            ],
        )

        filter_inputs = [
            analyzed_state,
            filter_parent,
            filter_topic,
            filter_sentiment,
            filter_hostility_only,
        ]
        for ctrl in (filter_parent, filter_topic, filter_sentiment, filter_hostility_only):
            ctrl.change(
                fn=format_review_table,
                inputs=filter_inputs,
                outputs=review_df,
            )

    return demo


def launch_ui(server_name: str = "127.0.0.1", server_port: int = 7860) -> None:
    """Launch the local-only monochrome Gradio interface (`share=False`)."""
    demo = build_interface()
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "share": False,
        "server_name": server_name,
        "server_port": server_port,
        "inbrowser": False,
    }
    if "theme" in launch_params:
        launch_kwargs["theme"] = build_monochrome_theme()
    if "css" in launch_params:
        launch_kwargs["css"] = MONOCHROME_CSS

    demo.launch(**launch_kwargs)


def parse_args() -> argparse.Namespace:
    arg_parser = argparse.ArgumentParser(
        description="Local-first Co-Parenting Communication NLP Analysis"
    )
    arg_parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the pipeline headlessly and write CSV, Markdown, and PDF reports to outputs/.",
    )
    arg_parser.add_argument(
        "--input",
        type=str,
        default=str(config.DEFAULT_DATA_PATH),
        help="Path to input .pdf, .csv, or .txt message export.",
    )
    arg_parser.add_argument(
        "--parent-a",
        type=str,
        default="",
        help="Explicit name(s)/aliases for Parent A (comma-separated).",
    )
    arg_parser.add_argument(
        "--parent-b",
        type=str,
        default="",
        help="Explicit name(s)/aliases for Parent B (comma-separated).",
    )
    arg_parser.add_argument(
        "--children",
        type=str,
        default="",
        help="Child name(s) to redact as [CHILD] (comma-separated).",
    )
    arg_parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Use Stratified K-Fold Few-Shot CV instead of Zero-Shot semantic matching.",
    )
    arg_parser.add_argument(
        "--hostility-threshold",
        type=float,
        default=config.HOSTILITY_THRESHOLD,
        help="Cosine similarity threshold above which Hostility overrides primary topic.",
    )
    arg_parser.add_argument(
        "--rescore-sentiment",
        action="store_true",
        help="Force local RoBERTa sentiment re-scoring even if sentiment columns exist.",
    )
    arg_parser.add_argument(
        "--calculate-metrics",
        action="store_true",
        help="Calculate ground-truth performance metrics and export evaluation_metrics.md.",
    )
    arg_parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Local port for Gradio interface (default: 7860).",
    )
    return arg_parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cli:
        result = run_analysis_pipeline(
            input_path=args.input,
            use_few_shot_cv=args.few_shot,
            hostility_threshold=args.hostility_threshold,
            parent_a_name=args.parent_a,
            parent_b_name=args.parent_b,
            child_names=args.children,
            force_rescore_sentiment=args.rescore_sentiment,
            calculate_metrics=args.calculate_metrics,
            run_explainability=True,
            generate_charts=True,
            export_charts_pdf=True,
        )
        plt.close("all")
        print(f"Speaker Mapping    : {result['parent_mapping']}")
        print(f"Categorized CSV    : {result['categorized_csv']}")
        print(f"Visualizations PDF : {result['visualizations_pdf']}")
        print(f"Summary Markdown   : {result['summary_md']}")
        if result["explainability_md"]:
            print(f"Explainability MD  : {result['explainability_md']}")
        if result["evaluation_md"]:
            print(f"Evaluation MD      : {result['evaluation_md']}")
        if result["evaluation_notice"]:
            print(f"Notice             : {result['evaluation_notice']}")
    else:
        launch_ui(server_port=args.port)


if __name__ == "__main__":
    main()