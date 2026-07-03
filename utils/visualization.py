"""
Visualization Module
Generates dark-themed interactive Plotly charts and WordClouds 
for dataset EDA, model comparison, and performance evaluation.
"""

from typing import Dict, Any, List, Tuple, Optional
import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from wordcloud import WordCloud
from PIL import Image

# Global Style Theme Colors
BG_COLOR = "#0e1117"
CARD_BG_COLOR = "rgba(30, 41, 59, 0.45)"
TEXT_COLOR = "#e2e8f0"
GRID_COLOR = "rgba(255, 255, 255, 0.07)"

COLOR_FAKE = "#ef4444"    # Crimson Red
COLOR_REAL = "#10b981"    # Emerald Green
COLOR_PRIMARY = "#6366f1" # Indigo
COLOR_SECONDARY = "#a855f7" # Purple
COLOR_TERTIARY = "#ec4899"  # Pink

def _apply_dark_theme(fig: go.Figure, title: str) -> go.Figure:
    """
    Helper function to apply dark-theme configuration to any Plotly figure.
    """
    fig.update_layout(
        title={
            "text": title,
            "y": 0.95,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
            "font": {"size": 16, "color": "#ffffff", "family": "Outfit"}
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_COLOR, "family": "Outfit"},
        margin={"t": 60, "b": 40, "l": 40, "r": 40},
        xaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_COLOR)
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_COLOR)
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.6)",
            bordercolor="rgba(255, 255, 255, 0.1)",
            borderwidth=1,
            font=dict(color=TEXT_COLOR)
        )
    )
    return fig


def plot_class_distribution(df: pd.DataFrame, label_col: str) -> go.Figure:
    """
    Plots a donut chart representing the distribution of Real vs. Fake news articles.
    """
    counts = df[label_col].value_counts().reset_index()
    counts.columns = ["Class", "Count"]
    
    # Capitalize classes for cleaner presentation
    counts["Class"] = counts["Class"].astype(str).str.capitalize()
    
    colors = [COLOR_FAKE if c.lower() == "fake" else COLOR_REAL for c in counts["Class"]]
    
    fig = px.pie(
        counts, 
        values="Count", 
        names="Class", 
        hole=0.4,
        color_discrete_sequence=colors
    )
    fig.update_traces(
        textinfo="percent+value",
        hoverinfo="label+value+percent",
        marker=dict(line=dict(color=BG_COLOR, width=2))
    )
    return _apply_dark_theme(fig, "Distribution of Real vs. Fake Articles")


def plot_text_length_distribution(df: pd.DataFrame, text_col: str, label_col: str) -> go.Figure:
    """
    Plots overlaid histograms of text word count distributions by class (Real vs. Fake).
    """
    df_temp = df.dropna(subset=[text_col]).copy()
    # Compute words count
    df_temp["Word Count"] = df_temp[text_col].apply(lambda x: len(str(x).split()))
    
    fig = px.histogram(
        df_temp,
        x="Word Count",
        color=label_col,
        marginal="box", # Adds a box plot on top
        barmode="overlay",
        color_discrete_map={"fake": COLOR_FAKE, "real": COLOR_REAL},
        labels={"Word Count": "Words Count", label_col: "Article Type"}
    )
    
    fig.update_traces(opacity=0.6)
    return _apply_dark_theme(fig, "Text Length Distribution (Word Count)")


def plot_top_authors(df: pd.DataFrame, author_col: str, label_col: str, top_n: int = 10) -> go.Figure:
    """
    Plots a stacked bar chart of the top authors and their publication counts by class.
    """
    # Exclude placeholders like Unknown or NaN
    df_temp = df[df[author_col].astype(str).str.lower().str.strip() != "unknown"].copy()
    df_temp = df_temp.dropna(subset=[author_col])
    
    author_counts = df_temp.groupby([author_col, label_col]).size().reset_index(name="Count")
    # Get overall top authors
    top_authors = df_temp[author_col].value_counts().head(top_n).index
    author_counts_filtered = author_counts[author_counts[author_col].isin(top_authors)]
    
    fig = px.bar(
        author_counts_filtered,
        y=author_col,
        x="Count",
        color=label_col,
        orientation="h",
        color_discrete_map={"fake": COLOR_FAKE, "real": COLOR_REAL},
        labels={author_col: "Author", "Count": "Number of Articles", label_col: "Article Type"}
    )
    
    # Sort order
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    return _apply_dark_theme(fig, f"Top {top_n} Authors by Post Frequency")


def plot_top_sources(df: pd.DataFrame, source_col: str, label_col: str, top_n: int = 10) -> go.Figure:
    """
    Plots a stacked bar chart of the top news sources by class.
    """
    df_temp = df.dropna(subset=[source_col]).copy()
    source_counts = df_temp.groupby([source_col, label_col]).size().reset_index(name="Count")
    top_sources = df_temp[source_col].value_counts().head(top_n).index
    source_counts_filtered = source_counts[source_counts[source_col].isin(top_sources)]
    
    fig = px.bar(
        source_counts_filtered,
        y=source_col,
        x="Count",
        color=label_col,
        orientation="h",
        color_discrete_map={"fake": COLOR_FAKE, "real": COLOR_REAL},
        labels={source_col: "Source Domain", "Count": "Number of Articles", label_col: "Article Type"}
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    return _apply_dark_theme(fig, f"Top {top_n} Sources by Post Frequency")


def plot_monthly_trend(df: pd.DataFrame, date_col: str, label_col: str) -> go.Figure:
    """
    Plots monthly publication timelines for Fake vs. Real news.
    """
    df_temp = df.copy()
    df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors="coerce")
    df_temp = df_temp.dropna(subset=[date_col])
    
    # Resample to Monthly Period
    df_temp["Month"] = df_temp[date_col].dt.to_period("M").dt.to_timestamp()
    
    trend = df_temp.groupby(["Month", label_col]).size().reset_index(name="Count")
    
    fig = px.line(
        trend,
        x="Month",
        y="Count",
        color=label_col,
        color_discrete_map={"fake": COLOR_FAKE, "real": COLOR_REAL},
        markers=True,
        labels={"Month": "Date Published", "Count": "Article Count", label_col: "Article Type"}
    )
    return _apply_dark_theme(fig, "Monthly Publishing Trend Over Time")


def plot_correlation_matrix(df: pd.DataFrame) -> go.Figure:
    """
    Plots a correlation matrix heatmap of numeric values including engagement rates.
    """
    # Create word counts and title lengths
    df_numeric = df.copy()
    if "text" in df_numeric.columns:
        df_numeric["text_word_count"] = df_numeric["text"].apply(lambda x: len(str(x).split()))
    if "title" in df_numeric.columns:
        df_numeric["title_char_len"] = df_numeric["title"].apply(lambda x: len(str(x)))
        
    cols = ["likes", "shares", "comments", "text_word_count", "title_char_len"]
    existing_cols = [c for c in cols if c in df_numeric.columns]
    
    corr = df_numeric[existing_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        hoverinfo="z"
    ))
    return _apply_dark_theme(fig, "Engagement & Metadata Correlation Matrix")


def generate_word_cloud(df: pd.DataFrame, text_col: str, class_filter: str) -> Image.Image:
    """
    Generates a WordCloud for a specific label class ('fake' or 'real').
    """
    df_filtered = df[df["label"].str.lower().str.strip() == class_filter]
    corpus = " ".join(df_filtered[text_col].dropna().astype(str))
    
    colormap = "Oranges" if class_filter == "fake" else "Greens"
    
    wc = WordCloud(
        background_color=BG_COLOR,
        width=800,
        height=400,
        max_words=100,
        colormap=colormap,
        contour_width=0,
    ).generate(corpus)
    
    return wc.to_image()


def plot_n_grams(df: pd.DataFrame, text_col: str, label_col: str, n: int = 2, top_n: int = 10) -> Tuple[go.Figure, go.Figure]:
    """
    Plots comparative bar charts of the most common N-grams in Real vs. Fake news.
    """
    def get_ngrams(corpus_series: pd.Series) -> List[Tuple[str, int]]:
        cleaned = corpus_series.dropna().astype(str).tolist()
        cleaned = [t for t in cleaned if t.strip()]
        if not cleaned:
            return []
        
        vec = CountVectorizer(ngram_range=(n, n), stop_words="english")
        try:
            bag = vec.fit_transform(cleaned)
            sums = bag.sum(axis=0)
            freqs = [(word, int(sums[0, idx])) for word, idx in vec.vocabulary_.items()]
            return sorted(freqs, key=lambda x: x[1], reverse=True)[:top_n]
        except Exception:
            return []

    # Get n-grams for fake and real
    fake_ngrams = get_ngrams(df[df[label_col].str.lower() == "fake"][text_col])
    real_ngrams = get_ngrams(df[df[label_col].str.lower() == "real"][text_col])

    # Plot Fake N-Grams
    fake_df = pd.DataFrame(fake_ngrams, columns=["N-gram", "Frequency"]) if fake_ngrams else pd.DataFrame(columns=["N-gram", "Frequency"])
    fig_fake = px.bar(
        fake_df, x="Frequency", y="N-gram", orientation="h",
        color_discrete_sequence=[COLOR_FAKE]
    )
    fig_fake.update_layout(yaxis={'categoryorder': 'total ascending'})
    _apply_dark_theme(fig_fake, f"Top {top_n} {n}-grams (Fake News)")

    # Plot Real N-Grams
    real_df = pd.DataFrame(real_ngrams, columns=["N-gram", "Frequency"]) if real_ngrams else pd.DataFrame(columns=["N-gram", "Frequency"])
    fig_real = px.bar(
        real_df, x="Frequency", y="N-gram", orientation="h",
        color_discrete_sequence=[COLOR_REAL]
    )
    fig_real.update_layout(yaxis={'categoryorder': 'total ascending'})
    _apply_dark_theme(fig_real, f"Top {top_n} {n}-grams (Real News)")

    return fig_fake, fig_real


def plot_model_comparison(comparison_df: pd.DataFrame) -> Tuple[go.Figure, go.Figure]:
    """
    Generates comparative visualizations showing model performance and speeds.
    """
    # 1. Performance Metrics Comparison (Accuracy, Precision, Recall, F1)
    melted_df = comparison_df.melt(
        id_vars=["Model Name"],
        value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
        var_name="Metric",
        value_name="Value"
    )
    
    fig_metrics = px.bar(
        melted_df,
        x="Model Name",
        y="Value",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY, "#3b82f6"]
    )
    fig_metrics.update_layout(yaxis_range=[0, 1.05])
    _apply_dark_theme(fig_metrics, "Model Classifier Performance Comparison")

    # 2. Timing Metrics Comparison (Training Time vs Prediction Time)
    melted_time = comparison_df.melt(
        id_vars=["Model Name"],
        value_vars=["Training Time (s)", "Prediction Time (s)"],
        var_name="Phase",
        value_name="Duration (s)"
    )
    
    fig_time = px.bar(
        melted_time,
        x="Model Name",
        y="Duration (s)",
        color="Phase",
        barmode="group",
        color_discrete_sequence=["#eab308", "#f97316"] # Amber and Orange
    )
    _apply_dark_theme(fig_time, "Training vs Inference Speed (Seconds)")

    return fig_metrics, fig_time


def plot_confusion_matrix_heatmap(cm: np.ndarray, labels: List[str]) -> go.Figure:
    """
    Plots a custom confusion matrix heatmap.
    """
    # Standardize classes name
    capitalized_labels = [str(l).capitalize() for l in labels]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=capitalized_labels,
        y=capitalized_labels,
        colorscale="Purples",
        text=cm,
        texttemplate="%{text}",
        hoverinfo="z"
    ))
    
    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="True Label"
    )
    return _apply_dark_theme(fig, "Best Model Confusion Matrix")


def plot_roc_curve_plotly(y_test: pd.Series, y_prob: np.ndarray, pos_label: str) -> go.Figure:
    """
    Generates an interactive ROC curve plot for the best model.
    """
    # Convert labels to binary based on pos_label
    y_test_binary = (y_test == pos_label).astype(int)
    
    # Grab probabilities for positive class
    # Model classes are sorted alphabetically by default in sklearn
    unique_labels = sorted(y_test.unique())
    pos_class_idx = unique_labels.index(pos_label)
    probs_pos = y_prob[:, pos_class_idx]
    
    fpr, tpr, _ = roc_curve(y_test_binary, probs_pos)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    
    # Add ROC line
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"ROC Curve (AUC = {roc_auc:.4f})",
        line=dict(color=COLOR_SECONDARY, width=3)
    ))
    
    # Add diagonal baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color=TEXT_COLOR, width=1, dash="dash")
    ))
    
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01])
    )
    return _apply_dark_theme(fig, f"Receiver Operating Characteristic (ROC)")


def plot_pr_curve_plotly(y_test: pd.Series, y_prob: np.ndarray, pos_label: str) -> go.Figure:
    """
    Generates an interactive Precision-Recall curve plot.
    """
    y_test_binary = (y_test == pos_label).astype(int)
    unique_labels = sorted(y_test.unique())
    pos_class_idx = unique_labels.index(pos_label)
    probs_pos = y_prob[:, pos_class_idx]
    
    precision, recall, _ = precision_recall_curve(y_test_binary, probs_pos)
    pr_auc = auc(recall, precision)
    
    fig = go.Figure()
    
    # Add PR line
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode="lines",
        name=f"PR Curve (AUC = {pr_auc:.4f})",
        line=dict(color=COLOR_TERTIARY, width=3)
    ))
    
    fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01])
    )
    return _apply_dark_theme(fig, f"Precision-Recall (PR) Curve")
