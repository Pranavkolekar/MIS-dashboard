"""Interactive Plotly chart builders styled in the warm beige & brown theme."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import ASPECT_PALETTE, THEME


SENTIMENT_COLORS = {
    "Positive": THEME["success"],
    "Neutral": THEME["warning"],
    "Negative": THEME["negative"],
    "Unlabeled": THEME["neutral"],
}


def apply_chart_theme(
    fig: go.Figure,
    title: str = "",
    height: int = 400,
    has_legend: bool = True,
) -> go.Figure:
    """Apply consistent editorial beige/brown layout with generous spacing so titles never collide with legends."""
    top_margin = (82 if has_legend else 58) if title else 24
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=THEME["dark_text"], family="Inter, Segoe UI, sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
        )
        if title
        else None,
        paper_bgcolor=THEME["card"],
        plot_bgcolor=THEME["card"],
        font=dict(color=THEME["dark_text"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=20, r=24, t=top_margin, b=36),
        hoverlabel=dict(
            bgcolor=THEME["card"],
            bordercolor=THEME["primary"],
            font=dict(color=THEME["dark_text"], size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,253,248,0.85)",
        ),
    )
    fig.update_xaxes(
        gridcolor="#EFE6D8",
        linecolor=THEME["border"],
        zerolinecolor=THEME["border"],
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#EFE6D8",
        linecolor=THEME["border"],
        zerolinecolor=THEME["border"],
        automargin=True,
    )
    return fig


def empty_chart_notice(
    message: str = "No records match the current filter selection.",
    title: str = "",
) -> go.Figure:
    """Return a clean themed placeholder figure when filters return no rows."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color=THEME["muted_text"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_chart_theme(fig, title=title, height=340)


def build_sentiment_donut(valid_df: pd.DataFrame, title: str = "Overall Sentiment Share") -> go.Figure:
    """Build donut chart of Positive / Neutral / Negative aspect counts."""
    if valid_df.empty:
        return empty_chart_notice(title=title)
    counts = (
        valid_df["sentiment_name"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Sentiment", "Count"]
    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        hole=0.58,
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(
        textinfo="percent",
        textposition="inside",
        insidetextorientation="horizontal",
        textfont_size=12,
        marker=dict(line=dict(color=THEME["card"], width=2.5)),
    )
    return apply_chart_theme(fig, title=title, height=370)


def build_aspect_stacked_bar(aspect_stats: pd.DataFrame, title: str = "Sentiment Breakdown by Aspect") -> go.Figure:
    """Build stacked horizontal bar chart comparing Positive/Neutral/Negative % across aspects."""
    if aspect_stats.empty:
        return empty_chart_notice(title=title)
    df = aspect_stats.sort_values("satisfaction_pct", ascending=True)
    fig = go.Figure()
    for col_name, name, color in [
        ("positive_pct", "Positive", THEME["success"]),
        ("neutral_pct", "Neutral", THEME["warning"]),
        ("negative_pct", "Negative", THEME["negative"]),
    ]:
        fig.add_trace(
            go.Bar(
                y=df["aspect_label"],
                x=df[col_name],
                name=name,
                orientation="h",
                marker_color=color,
                text=[f"{v:.1f}%" if v >= 9 else "" for v in df[col_name]],
                textposition="inside",
                hovertemplate="%{y}<br>" + name + ": %{x:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack", xaxis_title="Share of Labeled Responses (%)", xaxis=dict(range=[0, 100]))
    return apply_chart_theme(fig, title=title, height=385)


def build_satisfaction_lollipop_or_bar(
    aspect_stats: pd.DataFrame,
    metric_col: str = "satisfaction_pct",
    title: str = "Satisfaction Index by Aspect (0-100%)",
    color_hex: str | None = None,
) -> go.Figure:
    """Build clean horizontal bar chart for satisfaction or negative rate ranking."""
    if aspect_stats.empty:
        return empty_chart_notice(title=title)
    df = aspect_stats.sort_values(metric_col, ascending=True)
    bar_color = color_hex or THEME["primary"]
    fig = go.Figure(
        go.Bar(
            y=df["aspect_label"],
            x=df[metric_col],
            orientation="h",
            marker=dict(color=bar_color, line=dict(color=THEME["card"], width=1)),
            text=[f"{v:.1f}%" for v in df[metric_col]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}% (n=%{customdata})<extra></extra>",
            customdata=df["valid_count"],
        )
    )
    max_x = max(108, float(df[metric_col].max()) * 1.18) if metric_col == "satisfaction_pct" else max(28, float(df[metric_col].max()) * 1.24)
    fig.update_xaxes(range=[0, max_x], title="%")
    return apply_chart_theme(fig, title=title, height=375, has_legend=False)


def build_theme_breakdown_bar(
    aspect_df: pd.DataFrame,
    title: str = "Recurring Feedback Themes by Sentiment",
    top_n: int = 10,
    include_generic: bool = False,
) -> go.Figure:
    """Plot top themes extracted from comments stacked by sentiment."""
    valid = aspect_df[aspect_df["sentiment_label"].notna()].copy()
    if valid.empty:
        return empty_chart_notice(title=title)

    rows = []
    for _, r in valid.iterrows():
        for th in str(r["detected_themes"]).split(" | "):
            th = th.strip()
            if not th:
                continue
            if not include_generic and th in {"General Rating Only", "General Feedback"}:
                continue
            rows.append({"theme": th, "sentiment_name": r["sentiment_name"]})

    if not rows:
        return empty_chart_notice("No specific keyword themes detected for this selection.", title=title)

    tdf = pd.DataFrame(rows)
    counts = tdf.groupby(["theme", "sentiment_name"]).size().unstack(fill_value=0)
    for col in ["Positive", "Neutral", "Negative"]:
        if col not in counts.columns:
            counts[col] = 0
    counts["Total"] = counts[["Positive", "Neutral", "Negative"]].sum(axis=1)
    counts = counts.sort_values("Total", ascending=False).head(top_n).iloc[::-1]

    fig = go.Figure()
    for s_name, color in [
        ("Positive", THEME["success"]),
        ("Neutral", THEME["warning"]),
        ("Negative", THEME["negative"]),
    ]:
        fig.add_trace(
            go.Bar(
                y=counts.index,
                x=counts[s_name],
                name=s_name,
                orientation="h",
                marker_color=color,
            )
        )
    fig.update_layout(barmode="stack", xaxis_title="Mentions")
    return apply_chart_theme(fig, title=title, height=390)


def build_student_segment_chart(students_df: pd.DataFrame, title: str = "Student Satisfaction Segments") -> go.Figure:
    """Bar chart of student-level satisfaction segments."""
    if students_df.empty:
        return empty_chart_notice(title=title)
    order = ["All-Positive", "Generally Satisfied", "Mixed Experience", "Dissatisfied / At-Risk"]
    colors = [THEME["success"], THEME["primary"], THEME["warning"], THEME["negative"]]
    counts = students_df["satisfaction_segment"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=order,
            y=counts.values,
            marker_color=colors,
            text=counts.values,
            textposition="outside",
            hovertemplate="%{x}: %{y} students<extra></extra>",
        )
    )
    fig.update_yaxes(title="Number of Students", range=[0, max(10, int(counts.max()) * 1.20)])
    return apply_chart_theme(fig, title=title, height=375, has_legend=False)


def build_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Cross-Aspect Rating Correlation (Pearson r)") -> go.Figure:
    """Warm beige-brown-sage correlation heatmap across the 6 aspects."""
    if corr_df.empty:
        return empty_chart_notice(title=title)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns.tolist(),
            y=corr_df.index.tolist(),
            zmin=-0.2,
            zmax=1.0,
            colorscale=[
                [0.0, "#D8A39D"],
                [0.2, "#F5F0E7"],
                [0.6, "#C5A888"],
                [1.0, "#66856A"],
            ],
            colorbar=dict(thickness=14, len=0.82),
            text=np.round(corr_df.values, 2),
            texttemplate="%{text:.2f}",
            textfont={"size": 12, "color": THEME["dark_text"]},
            hovertemplate="%{y} vs %{x}: r = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_chart_theme(fig, title=title, height=430, has_legend=False)


def build_confusion_matrix_plotly(
    cm: list[list[int]],
    labels: list[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Interactive Plotly confusion matrix heatmap."""
    cm_arr = np.asarray(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_arr,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#FFFDF8"], [0.5, "#D9C3AC"], [1.0, "#9B7653"]],
            text=cm_arr,
            texttemplate="%{text}",
            textfont={"size": 13},
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Predicted Label")
    fig.update_yaxes(title="True Label", autorange="reversed")
    return apply_chart_theme(fig, title=title, height=390, has_legend=False)


def build_word_count_distribution(aspect_df: pd.DataFrame, title: str = "Comment Length vs. Sentiment") -> go.Figure:
    """Interactive box plot comparing word count across sentiment polarities."""
    valid = aspect_df[aspect_df["sentiment_label"].notna()].copy()
    if valid.empty:
        return empty_chart_notice(title=title)
    fig = px.box(
        valid,
        x="sentiment_name",
        y="word_count",
        color="sentiment_name",
        category_orders={"sentiment_name": ["Positive", "Neutral", "Negative"]},
        color_discrete_map=SENTIMENT_COLORS,
        points="outliers",
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Sentiment")
    fig.update_yaxes(title="Words per Comment")
    return apply_chart_theme(fig, title=title, height=375, has_legend=False)


def build_prediction_prob_bar(prob_dict: dict[str, float], title: str, color_map: dict[str, str] | None = None) -> go.Figure:
    """Horizontal probability bar chart for live ML inference confidence."""
    items = sorted(prob_dict.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    vals = [round(v * 100, 1) for _, v in items]
    colors = [color_map.get(k, THEME["primary"]) if color_map else THEME["primary"] for k in labels]
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_xaxes(range=[0, 114], title="Confidence (%)")
    return apply_chart_theme(fig, title=title, height=285, has_legend=False)
