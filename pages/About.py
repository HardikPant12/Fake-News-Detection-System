"""
About Page
Provides technical documentation on project methodologies, system architecture,
algorithmic details, and developer credentials.
"""

import streamlit as st
from utils.helpers import render_header, render_footer

render_header(
    title="System Info & Methodology",
    subtitle="Documentation, architecture designs, and machine learning details"
)

st.markdown(
    """
    <div class="glass-card">
        <h3 style="margin-top:0; color:#6366f1;">📐 Project Architecture Flow</h3>
        <p>
            The diagram below illustrates the modular data flow, starting from raw social media posts 
            to interactive analytics and Explainable AI (XAI) predictions.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Render Mermaid diagram in Streamlit using st.markdown
# Note: Streamlit markdown supports native mermaid rendering in newer versions, or we can write it in a clean code block.
st.markdown(
    """
    ```mermaid
    graph TD
        A[Raw XLSX/CSV Dataset] --> B[Data Mapping & Cleansing]
        B --> C[NLP Preprocessing Pipeline]
        C --> D[TF-IDF Vector Space Model]
        D --> E[Multi-Classifier Trainer]
        E --> F[Logistic Regression / Naive Bayes / SVM / RF / GB]
        F --> G[F1-Score Champion Identification]
        G --> H[Model Serialization via Joblib]
        H --> I[Real-time Inference Dashboard]
        I --> J[Leave-One-Out Local Perturbation XAI]
        I --> K[Multi-Factor Reliability Score]
    ```
    """,
    unsafe_allow_html=True
)

col_about1, col_about2 = st.columns(2, gap="large")

with col_about1:
    st.markdown(
        """
        <div class="glass-card" style="height: 100%;">
            <h3 style="margin-top:0; color:#a855f7;">🧪 Natural Language Processing Details</h3>
            <h4 style="color:#ffffff; margin-bottom:0.2rem;">1. NLP Preprocessing Pipeline</h4>
            <p style="font-size:0.9rem; line-height:1.6; color:#94a3b8;">
                Text cleaning is critical to remove noise (HTML markups, web addresses, emoji symbols, and numbers). 
                We then convert tokens to lowercase and strip English stopwords (words like "the", "is", "at" that carry little semantic weight). 
                Finally, we perform <b>WordNet Lemmatization</b> to reduce words to their base dictionary forms (e.g. <i>running</i>, <i>runs</i> -> <i>run</i>).
            </p>
            <h4 style="color:#ffffff; margin-bottom:0.2rem;">2. TF-IDF Feature Extraction</h4>
            <p style="font-size:0.9rem; line-height:1.6; color:#94a3b8;">
                The Term Frequency-Inverse Document Frequency (TF-IDF) converts textual sequences into numeric vectors:
                $$TF\\text{-}IDF(t, d, D) = TF(t, d) \\times IDF(t, D)$$
                Where Term Frequency (TF) measures term density in a single post, and Inverse Document Frequency (IDF) scales down terms that appear too frequently across all posts (reducing the weight of common corpus vocabulary).
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_about2:
    st.markdown(
        """
        <div class="glass-card" style="height: 100%;">
            <h3 style="margin-top:0; color:#ec4899;">🤖 Classification Algorithms</h3>
            <ul style="font-size:0.9rem; padding-left:1.2rem; line-height:1.6; color:#94a3b8; margin-top:0;">
                <li>
                    <b>Logistic Regression:</b> Models classification probability using a sigmoid function over a linear combination of text term features. Highly effective for high-dimensional, sparse text vectors.
                </li>
                <li style="margin-top:0.4rem;">
                    <b>Multinomial Naive Bayes:</b> Simplifies calculations by assuming absolute independence between features. It uses Bayes' Theorem to find class probabilities based on term frequencies. Very fast and robust.
                </li>
                <li style="margin-top:0.4rem;">
                    <b>Linear Support Vector Machine (SVM):</b> Identifies the optimal high-dimensional hyperplane that maximizes the margin of separation between the real and fake news classes.
                </li>
                <li style="margin-top:0.4rem;">
                    <b>Random Forest:</b> Ensemble model that fits multiple decision trees on bootstrap datasets, averaging tree votes. Highly robust to overfitting.
                </li>
                <li style="margin-top:0.4rem;">
                    <b>Gradient Boosting:</b> Sequence-based ensemble where trees are fitted to minimize prediction residuals of preceding estimators. Provides state-of-the-art non-linear decision bounds.
                </li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="glass-card">
        <h3 style="margin-top:0; color:#3b82f6;">🛠️ Technology Stack</h3>
        <table style="width:100%; border-collapse: collapse; font-size:0.95rem; line-height:1.7;">
            <tr><td style="padding:4px 0; color:#94a3b8; width:200px;">User Interface:</td><td>Streamlit (SaaS Theme Override, st.navigation layout)</td></tr>
            <tr><td style="padding:4px 0; color:#94a3b8;">Data Processing:</td><td>Pandas, NumPy, OpenPyXL</td></tr>
            <tr><td style="padding:4px 0; color:#94a3b8;">NLP Engine:</td><td>NLTK (Lemmatizers, Tokenizers, Stopword sets)</td></tr>
            <tr><td style="padding:4px 0; color:#94a3b8;">Machine Learning:</td><td>Scikit-Learn (TF-IDF Vectorizer, Classifiers, Evaluation modules)</td></tr>
            <tr><td style="padding:4px 0; color:#94a3b8;">Visualizations:</td><td>Plotly Express & Plotly Graph Objects, WordCloud, Matplotlib</td></tr>
            <tr><td style="padding:4px 0; color:#94a3b8;">Serialization:</td><td>Joblib</td></tr>
        </table>
    </div>
    """,
    unsafe_allow_html=True
)

# Footer
render_footer()
