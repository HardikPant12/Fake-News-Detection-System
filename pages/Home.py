"""
Home Dashboard Page
Presents the project summary, displays high-level KPIs based on loaded datasets,
and provides a quick start guide.
"""

import streamlit as st
import pandas as pd
import os
from utils.helpers import render_header, render_kpi_cards, render_footer
from utils.preprocessing import preprocess_text

def load_default_data() -> None:
    """
    Attempts to load the default dataset if no dataset is active in the session state.
    """
    default_path = os.path.join("data", "fake_news_dataset.xlsx")
    if st.session_state["raw_data"] is None and os.path.exists(default_path):
        try:
            df = pd.read_excel(default_path)
            st.session_state["raw_data"] = df
        except Exception:
            pass

# Ensure default data is loaded
load_default_data()

# Header Section
render_header(
    title="Fake News Detection System",
    subtitle="AI-Powered NLP Pipeline for Fact-Checking & Misinformation Analytics on Social Media"
)

# KPI Section
if st.session_state["raw_data"] is not None:
    df = st.session_state["raw_data"]
    
    # Compute metrics
    total_articles = len(df)
    
    # Safely get label counts
    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col:
        fake_count = df[label_col].astype(str).str.lower().str.strip().eq("fake").sum()
        real_count = df[label_col].astype(str).str.lower().str.strip().eq("real").sum()
    else:
        fake_count, real_count = 0, 0
        
    # Text length analysis
    text_col = next((c for c in df.columns if c.lower() == "text"), None)
    if text_col:
        avg_words = df[text_col].dropna().apply(lambda x: len(str(x).split())).mean()
    else:
        avg_words = 0.0
        
    # Engagement analysis (likes + shares + comments)
    likes_col = next((c for c in df.columns if c.lower() == "likes"), None)
    shares_col = next((c for c in df.columns if c.lower() == "shares"), None)
    comments_col = next((c for c in df.columns if c.lower() == "comments"), None)
    
    engagement_sum = 0.0
    if likes_col:
        engagement_sum += df[likes_col].fillna(0).mean()
    if shares_col:
        engagement_sum += df[shares_col].fillna(0).mean()
    if comments_col:
        engagement_sum += df[comments_col].fillna(0).mean()
        
    render_kpi_cards(
        total=total_articles,
        fake=fake_count,
        real=real_count,
        avg_words=avg_words,
        avg_engagement=engagement_sum
    )
else:
    # Fallback default static KPIs if data reading fails
    st.info("💡 Load a dataset on the 'Dataset Explorer' page to populate live analytics.")
    render_kpi_cards(total=0, fake=0, real=0, avg_words=0.0, avg_engagement=0.0)

# Main Dashboard Content Grid
col1, col2 = st.columns([3, 2], gap="large")

with col1:
    st.markdown(
        """
        <div class="glass-card">
            <h3 style="margin-top:0; color:#6366f1;">🛡️ System Overview</h3>
            <p>
                In the digital era, social media is flooded with misinformation, clickbait, and fabricated stories. 
                This platform provides social media analysts, journalists, and ML engineers with a <b>production-grade 
                fact-checking workspace</b>.
            </p>
            <p>
                Our system uses advanced <b>Natural Language Processing (NLP)</b> techniques and <b>Supervised Machine Learning</b> 
                to analyze the semantic features of posts, training classification engines to distinguish between 
                credible reporting and fake news.
            </p>
            <h4 style="color:#a855f7; margin-bottom: 0.5rem;">Pipeline Stages</h4>
            <ul style="padding-left:1.2rem; line-height: 1.6;">
                <li><b>Data Preprocessing:</b> Standardized text cleaning, HTML stripping, emoji filtering, and word lemmatization.</li>
                <li><b>Interactive Analytics:</b> Insightful Exploratory Data Analysis, word frequency plots, n-gram maps, and social engagement correlations.</li>
                <li><b>Model comparison:</b> Multi-model benchmarking comparing Naive Bayes, Linear SVM, Gradient Boosting, and Random Forests.</li>
                <li><b>Explainable AI (XAI):</b> Local perturbation checks highlighting the specific words driving classifier predictions.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class="glass-card">
            <h3 style="margin-top:0; color:#ec4899;">🚀 Quick Start Guide</h3>
            <ol style="padding-left: 1.2rem; line-height: 1.8;">
                <li>
                    <b>Explore Dataset:</b> Navigate to the <b>Dataset Explorer</b> page. Review the default 6,000 post spreadsheet, 
                    or upload a custom Excel/CSV file and map columns dynamically.
                </li>
                <li>
                    <b>Analyze Text:</b> Visit <b>Interactive Analytics</b> to generate interactive trend lines, check author distributions, 
                    view class-specific word clouds, and plot bigrams/trigrams.
                </li>
                <li>
                    <b>Train Classifiers:</b> Open the <b>Model Trainer</b>. Configure your TF-IDF vectorizer parameters, click 
                    "Train & Benchmark Models", and see which model emerges as the champion.
                </li>
                <li>
                    <b>Run Predictions:</b> Use the <b>Real-time Detector</b> to input news snippets. Check predictions instantly with 
                    full Explainable AI keyword tracking and credibility meters.
                </li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("### ⚙️ Quick Actions")
action_col1, action_col2, action_col3 = st.columns(3)

with action_col1:
    if st.button("Explore Raw Dataset 📊", use_container_width=True):
        st.switch_page(st.Page("pages/Dataset.py"))

with action_col2:
    if st.button("Train Classification Models 🤖", use_container_width=True):
        st.switch_page(st.Page("pages/Train_Model.py"))

with action_col3:
    if st.button("Test Real-time Predictor 🔍", use_container_width=True):
        st.switch_page(st.Page("pages/Predict.py"))

# Footer
render_footer()
