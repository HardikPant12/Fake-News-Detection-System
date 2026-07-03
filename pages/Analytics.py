"""
Interactive Analytics Page
Generates interactive EDA dashboards using Plotly and WordCloud visualization.
Organizes content into clean tabs: Overview, Engagement, Text Metrics, and Linguistic Patterns.
"""

import streamlit as st
import pandas as pd
from utils.helpers import render_header, render_footer
from utils.visualization import (
    plot_class_distribution,
    plot_text_length_distribution,
    plot_top_authors,
    plot_top_sources,
    plot_monthly_trend,
    plot_correlation_matrix,
    generate_word_cloud,
    plot_n_grams
)

# Header Section
render_header(
    title="Exploratory Data Analysis",
    subtitle="Interactive Analytics & Linguistic Insights on Social Media Posts"
)

# Verify if data is loaded
if st.session_state["raw_data"] is None:
    st.info("💡 Please load a dataset on the 'Dataset Explorer' page first to view analytics.")
else:
    df = st.session_state["raw_data"]
    
    # Identify key columns in mapped df
    text_col = "text"
    label_col = "label"
    author_col = "author"
    source_col = "source"
    date_col = "date_published"
    
    # Create Tabs for neat SaaS-like layout
    tab_overview, tab_metrics, tab_linguistic, tab_engagement = st.tabs([
        "📊 General Overview",
        "📏 Text Metrics",
        "🔤 Linguistic Patterns",
        "📈 Engagement & Metadata"
    ])
    
    # ------------------ TAB 1: OVERVIEW ------------------
    with tab_overview:
        st.markdown("### 📋 General Insights")
        col_grid1, col_grid2 = st.columns(2)
        
        with col_grid1:
            try:
                fig_class = plot_class_distribution(df, label_col)
                st.plotly_chart(fig_class, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting class distribution: {e}")
                
        with col_grid2:
            try:
                if df[date_col].dropna().astype(str).str.strip().str.len().gt(0).any():
                    fig_trend = plot_monthly_trend(df, date_col, label_col)
                    st.plotly_chart(fig_trend, use_container_width=True)
                else:
                    st.info("📅 Publishing date column has invalid or empty values. Trend timeline skipped.")
            except Exception as e:
                st.error(f"Error plotting monthly trend: {e}")
                
        st.markdown("---")
        col_grid3, col_grid4 = st.columns(2)
        
        with col_grid3:
            try:
                fig_auth = plot_top_authors(df, author_col, label_col)
                st.plotly_chart(fig_auth, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting top authors: {e}")
                
        with col_grid4:
            try:
                fig_source = plot_top_sources(df, source_col, label_col)
                st.plotly_chart(fig_source, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting top sources: {e}")
                
    # ------------------ TAB 2: TEXT METRICS ------------------
    with tab_metrics:
        st.markdown("### 📏 Word Length Distributions")
        try:
            fig_len = plot_text_length_distribution(df, text_col, label_col)
            st.plotly_chart(fig_len, use_container_width=True)
        except Exception as e:
            st.error(f"Error plotting text length distribution: {e}")

        # Add minor metrics summary
        df_temp = df.copy()
        df_temp["wc"] = df_temp[text_col].apply(lambda x: len(str(x).split()))
        df_stats = df_temp.groupby(label_col)["wc"].describe().reset_index()
        
        st.markdown("#### Text Word Count Statistics by Class")
        st.dataframe(df_stats, use_container_width=True)
        
    # ------------------ TAB 3: LINGUISTIC PATTERNS ------------------
    with tab_linguistic:
        st.markdown("### 🔤 Word Clouds & Phrase Frequencies")
        
        # Word Clouds Side-by-Side
        col_wc1, col_wc2 = st.columns(2)
        
        with col_wc1:
            st.markdown("<h4 style='text-align:center; color:#ef4444;'>☁️ Fake News Word Cloud</h4>", unsafe_allow_html=True)
            try:
                # Use clean_text if preprocessed, otherwise raw text
                txt_cloud_col = "clean_text" if "clean_text" in df.columns else text_col
                img_fake = generate_word_cloud(df, txt_cloud_col, "fake")
                st.image(img_fake, use_container_width=True)
            except Exception as e:
                st.error(f"Error generating WordCloud: {e}")
                
        with col_wc2:
            st.markdown("<h4 style='text-align:center; color:#10b981;'>☁️ Real News Word Cloud</h4>", unsafe_allow_html=True)
            try:
                txt_cloud_col = "clean_text" if "clean_text" in df.columns else text_col
                img_real = generate_word_cloud(df, txt_cloud_col, "real")
                st.image(img_real, use_container_width=True)
            except Exception as e:
                st.error(f"Error generating WordCloud: {e}")
                
        st.markdown("---")
        st.markdown("### 🔠 N-gram Analysis")
        
        # Choice of N-gram size
        ngram_size = st.slider("Select N-gram Size (Words in Sequence)", min_value=1, max_value=3, value=2)
        
        txt_ng_col = "clean_text" if "clean_text" in df.columns else text_col
        fig_ng_fake, fig_ng_real = plot_n_grams(df, txt_ng_col, label_col, n=ngram_size, top_n=10)
        
        col_ng1, col_ng2 = st.columns(2)
        with col_ng1:
            st.plotly_chart(fig_ng_fake, use_container_width=True)
        with col_ng2:
            st.plotly_chart(fig_ng_real, use_container_width=True)
            
    # ------------------ TAB 4: ENGAGEMENT & METADATA ------------------
    with tab_engagement:
        st.markdown("### 📈 Engagement & Correlations")
        col_corr1, col_corr2 = st.columns([3, 2])
        
        with col_corr1:
            try:
                fig_corr = plot_correlation_matrix(df)
                st.plotly_chart(fig_corr, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting correlation matrix: {e}")
                
        with col_corr2:
            st.markdown(
                """
                <div class="glass-card" style="height: 100%;">
                    <h4 style="margin-top:0; color:#ec4899;">💡 Engagement Insights</h4>
                    <p style="font-size:0.95rem; line-height:1.6;">
                        Analysing correlations between metadata properties can highlight differences in how readers interact with 
                        verified versus sensationalized news contents:
                    </p>
                    <ul style="font-size:0.9rem; padding-left:1.2rem; line-height:1.7;">
                        <li><b>Likes, Shares, and Comments</b> typically exhibit strong positive correlations, reflecting standard compounding viral social amplification.</li>
                        <li><b>Text Length vs. Engagement:</b> Long-form articles may show different engagement profiles compared to short, clickbait-style headers.</li>
                        <li><b>Sensational Headlines:</b> Clickbait headers (characterized by excessive capitals and punctuation) may get high initial click-throughs but lower overall reading retention.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown("---")
        st.markdown("#### Average Social Engagement by Class")
        
        # Summarize averages of likes, shares, comments by class
        cols_eng = ["likes", "shares", "comments"]
        existing_eng = [c for c in cols_eng if c in df.columns]
        
        if existing_eng:
            df_eng_stats = df.groupby(label_col)[existing_eng].mean().reset_index()
            st.dataframe(df_eng_stats, use_container_width=True)
        else:
            st.info("Engagement metadata columns are not mapped. Averages unavailable.")

# Footer
render_footer()
