"""Page 5: Predictive & Sentiment Analytics (Saved Joblib Models & Evaluation)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import THEME
from ml.predict import ModelBundleNotFoundError, predict_feedback, score_unlabeled_records
from utils.charts import (
    SENTIMENT_COLORS,
    apply_chart_theme,
    build_confusion_matrix_plotly,
    build_prediction_prob_bar,
)
from utils.data_loader import (
    get_ml_bundle,
    load_cleaned_aspect_data,
    load_cleaned_student_data,
    load_model_report,
)
from utils.filter_navbar import apply_navbar_filters, render_filter_navbar
from utils.page_helpers import (
    init_page,
    render_insight_card,
    render_kpi_row,
    render_page_hero,
)

init_page("Predictive & Sentiment ML", page_icon="🤖", nav_key="p05")

render_page_hero(
    eyebrow="Page 05 · NLP & Machine Learning Intelligence",
    title="Predictive & Sentiment Analytics",
    subtitle=(
        "Pre-trained TF-IDF + linear classification models loaded from Joblib for real-time sentiment scoring, "
        "category routing, leakage-safe benchmark inspection, and scoring of unlabeled survey entries."
    ),
)

try:
    bundle = get_ml_bundle()
    report = load_model_report() or bundle.get("report", {})
    aspects_df = load_cleaned_aspect_data()
    students_df = load_cleaned_student_data()
except (ModelBundleNotFoundError, FileNotFoundError) as exc:
    st.error(str(exc))
    st.stop()

filter_state = render_filter_navbar(aspects_df, page_key="p05")
filtered_aspects, _ = apply_navbar_filters(aspects_df, students_df, filter_state)

sent_task = report.get("sentiment_task", {})
cat_task = report.get("category_task", {})
sent_cv = sent_task.get("best_cv_metrics", {})
cat_cv = cat_task.get("best_cv_metrics", {})
dedup_audit = sent_task.get("unique_phrasing_audit", {}).get("cv_metrics", {})

render_kpi_row(
    [
        {
            "label": "Sentiment Model (3-Class)",
            "value": f"{sent_cv.get('macro_f1', 0):.3f} F1",
            "delta": f"{sent_task.get('best_model_name', '')} · Acc {sent_cv.get('accuracy', 0)*100:.1f}%",
            "tone": "positive",
        },
        {
            "label": "Unique-Text Audit F1",
            "value": f"{dedup_audit.get('macro_f1', 0):.3f}",
            "delta": f"Deduplicated phrasings (Acc {dedup_audit.get('accuracy', 0)*100:.1f}%)",
            "tone": "default",
        },
        {
            "label": "Category Router (6-Class)",
            "value": f"{cat_cv.get('macro_f1', 0):.3f} F1",
            "delta": f"{cat_task.get('best_model_name', '')} · Acc {cat_cv.get('accuracy', 0)*100:.1f}%",
            "tone": "positive",
        },
        {
            "label": "Leakage Control",
            "value": "5-Fold Grouped",
            "delta": "StratifiedGroupKFold by student_id",
        },
    ]
)

st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

tab_live, tab_eval, tab_drivers, tab_slice, tab_unlabeled = st.tabs(
    [
        "Live Feedback Analyzer",
        "Model Benchmarks & Confusion Matrices",
        "Predictive N-Grams & Drivers",
        "Filtered Slice Prediction Audit",
        "Score Missing-Label Records",
    ]
)

with tab_live:
    with st.container(border=True, key="card_panel_p05_live"):
        st.markdown(
            """
            <div class="section-title">Interactive Feedback Classifier</div>
            <div class="section-caption" style="margin-bottom: 12px;">
                Enter any student review to predict sentiment polarity, likely university aspect category, and keyword themes using pre-trained models.
            </div>
            """,
            unsafe_allow_html=True,
        )

        sample_options = {
            "Custom input": "",
            "Positive Teaching": "Teachers are very punctual, interactive, and explain complex concepts clearly with real examples.",
            "Negative Lab Work": "Lab systems are often not working and three hours of practical file work feels too long without proper evaluation.",
            "Negative Library": "Very few copies of reference books are available during exams and the 1-week issue duration is too short.",
            "Neutral / Mixed Exam": "Examination pattern and marks distribution are good, but paper checking is very strict and OMR answer keys are not shared.",
        }
        chosen_sample = st.selectbox("Try an example comment or type your own below:", list(sample_options.keys()))
        default_txt = sample_options[chosen_sample] if chosen_sample != "Custom input" else (
            "Lab instruments are outdated and evaluations feel strict, though faculty explain theory nicely."
        )
        user_text = st.text_area("Student Feedback Comment", value=default_txt, height=110)
        analyze_clicked = st.button("Analyze Feedback", type="primary")

    if analyze_clicked:
        res = predict_feedback(user_text, bundle=bundle)
        if not res["valid"]:
            st.warning(res["error"])
        else:
            p1, p2, p3 = st.columns(3)
            tone_badge = {"Positive": "success", "Neutral": "warning", "Negative": "negative"}.get(
                res["sentiment_label"], "default"
            )
            with p1:
                render_insight_card(
                    "Predicted Sentiment",
                    f"{res['sentiment_label']} ({res['sentiment_confidence']*100:.1f}% confidence)",
                    tone=tone_badge,
                )
            with p2:
                render_insight_card(
                    "Predicted Category",
                    f"{res['aspect_label']} ({res['aspect_confidence']*100:.1f}% confidence)",
                    tone="default",
                )
            with p3:
                render_insight_card(
                    "Detected Themes",
                    ", ".join(res["detected_themes"]) if res["detected_themes"] else "General Feedback",
                    tone="default",
                )

            if res["is_generic_short"]:
                st.info(
                    "Note: Very short generic replies (e.g., 'good', 'average') carry minimal topical cues; "
                    "category prediction is most reliable on descriptive multi-word comments (>= 3 words)."
                )

            pc1, pc2 = st.columns(2)
            with pc1:
                st.plotly_chart(
                    build_prediction_prob_bar(
                        res["sentiment_probabilities"],
                        "Sentiment Class Probabilities",
                        color_map=SENTIMENT_COLORS,
                    ),
                    width="stretch",
                    key="p05_chart_pred_sent",
                )
            with pc2:
                st.plotly_chart(
                    build_prediction_prob_bar(
                        res["aspect_probabilities"],
                        "Aspect Category Probabilities",
                    ),
                    width="stretch",
                    key="p05_chart_pred_cat",
                )

with tab_eval:
    st.markdown("### 1. Aspect Sentiment Classification (Negative / Neutral / Positive)")
    comp_sent = pd.DataFrame(sent_task.get("comparison", []))
    if not comp_sent.empty:
        st.dataframe(comp_sent, width="stretch", hide_index=True)

    ec1, ec2 = st.columns(2)
    with ec1:
        st.plotly_chart(
            build_confusion_matrix_plotly(
                sent_cv.get("confusion_matrix", []),
                sent_cv.get("labels", []),
                f"Sentiment Out-of-Fold Confusion Matrix ({sent_task.get('best_model_name', '')})",
            ),
            width="stretch",
            key="p05_chart_cm_sent",
        )
    with ec2:
        per_cls_sent = pd.DataFrame(sent_cv.get("per_class", {})).T.reset_index().rename(columns={"index": "Class"})
        st.markdown("**Per-Class Metrics (5-Fold Student-Grouped CV)**")
        st.dataframe(per_cls_sent, width="stretch", hide_index=True)
        render_insight_card(
            "Why Macro-F1 Matters Here",
            f"Positive comments comprise ~73% of labeled entries while Neutral (~14%) and Negative (~13%) are minorities. Class-balanced linear models handle minority neutral/negative detection far better than tree ensembles on sparse TF-IDF.",
            tone="default",
        )

    st.markdown("---")
    st.markdown("### 2. Feedback Category / Aspect Routing (6 Classes)")
    st.caption(cat_task.get("limitation_note", ""))
    comp_cat = pd.DataFrame(cat_task.get("comparison", []))
    if not comp_cat.empty:
        st.dataframe(comp_cat, width="stretch", hide_index=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        st.plotly_chart(
            build_confusion_matrix_plotly(
                cat_cv.get("confusion_matrix", []),
                cat_cv.get("labels", []),
                f"Category Out-of-Fold Confusion Matrix ({cat_task.get('best_model_name', '')})",
            ),
            width="stretch",
            key="p05_chart_cm_cat",
        )
    with cc2:
        per_cls_cat = pd.DataFrame(cat_cv.get("per_class", {})).T.reset_index().rename(columns={"index": "Aspect"})
        st.markdown("**Per-Aspect Routing Metrics (Substantive Comments)**")
        st.dataframe(per_cls_cat, width="stretch", hide_index=True)

with tab_drivers:
    st.markdown("### Top Informative Word N-Grams per Sentiment Class")
    terms_dict = sent_task.get("top_informative_terms", {})
    if terms_dict:
        tcols = st.columns(3)
        for col, s_name, color in zip(
            tcols,
            ["Positive", "Neutral", "Negative"],
            [THEME["success"], THEME["warning"], THEME["negative"]],
        ):
            items = terms_dict.get(s_name, [])
            with col:
                if items:
                    tdf = pd.DataFrame(items).iloc[::-1]
                    fig_t = px.bar(
                        tdf,
                        x="weight",
                        y="term",
                        orientation="h",
                        color_discrete_sequence=[color],
                    )
                    fig_t.update_xaxes(title="Log-Odds Weight")
                    fig_t.update_yaxes(title="")
                    st.plotly_chart(
                        apply_chart_theme(fig_t, f"Top '{s_name}' Signals", height=360, has_legend=False),
                        width="stretch",
                        key=f"p05_chart_ngram_{s_name}",
                    )

    st.markdown("### Leave-One-Aspect-Out Satisfaction Driver Analysis")
    driver_df = pd.DataFrame(report.get("driver_analysis", []))
    if not driver_df.empty:
        st.dataframe(
            driver_df.rename(
                columns={
                    "aspect_label": "Aspect",
                    "mean_polarity": "Mean Polarity",
                    "negative_rate_pct": "Negative Rate (%)",
                    "corr_with_other_aspects_mean": "Corr w/ Rest-of-Experience (r)",
                }
            )[["Aspect", "Mean Polarity", "Negative Rate (%)", "Corr w/ Rest-of-Experience (r)"]],
            width="stretch",
            hide_index=True,
        )

with tab_slice:
    st.markdown("### Saved Model Predictions on Active Filtered Slice")
    st.caption(
        "Applies the pre-trained Joblib sentiment classifier to whichever records match your top Filter Navbar."
    )
    slice_valid = filtered_aspects[
        filtered_aspects["sentiment_label"].notna()
        & (filtered_aspects["ml_text"].fillna("").astype(str).str.strip() != "")
    ].copy()
    if slice_valid.empty:
        st.info("No labeled records match the current filter selection.")
    else:
        slice_texts = slice_valid["ml_text"].astype(str).tolist()
        slice_preds = bundle["sentiment_model"].predict(slice_texts)
        slice_valid["predicted_code"] = [int(x) for x in slice_preds]
        slice_valid["predicted_sentiment"] = slice_valid["predicted_code"].map({-1: "Negative", 0: "Neutral", 1: "Positive"})
        slice_valid["is_match"] = slice_valid["sentiment_label"].astype(int) == slice_valid["predicted_code"]
        match_rate = float(slice_valid["is_match"].mean() * 100.0)
        st.info(
            f"Evaluated **{len(slice_valid)}** matching records · Model-Label Agreement: **{match_rate:.1f}%** "
            f"({int(slice_valid['is_match'].sum())} matches, {int((~slice_valid['is_match']).sum())} disagreements)"
        )
        show_slice = slice_valid[
            ["student_id", "aspect_label", "sentiment_name", "predicted_sentiment", "is_match", "clean_comment"]
        ].rename(
            columns={
                "student_id": "Student",
                "aspect_label": "Aspect",
                "sentiment_name": "True Label",
                "predicted_sentiment": "Model Prediction",
                "is_match": "Match",
                "clean_comment": "Feedback Comment",
            }
        )
        st.dataframe(show_slice, width="stretch", hide_index=True)

with tab_unlabeled:
    st.markdown("### Model Predictions for Missing-Label Survey Entries")
    st.caption(
        "The source dataset has 5 cells with comments but missing polarity ratings. "
        "Below are transparent model predictions (never merged into ground-truth statistics)."
    )
    unlabeled_scored = score_unlabeled_records(filtered_aspects, bundle=bundle)
    if unlabeled_scored.empty:
        st.info("No missing-label records match the current filter selection.")
    else:
        show_cols = [
            "student_id",
            "raw_excel_row",
            "aspect_label",
            "clean_comment",
            "predicted_sentiment_name",
            "prediction_confidence",
        ]
        st.dataframe(unlabeled_scored[show_cols], width="stretch", hide_index=True)
