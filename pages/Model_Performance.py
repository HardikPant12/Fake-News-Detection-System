"""
Model Performance Page
Visualizes detailed evaluation statistics including multi-model comparison charts,
confusion matrices, ROC curves, and Precision-Recall curves.
"""

import streamlit as st
import pandas as pd
from utils.helpers import render_header, render_footer
from utils.visualization import (
    plot_model_comparison,
    plot_confusion_matrix_heatmap,
    plot_roc_curve_plotly,
    plot_pr_curve_plotly
)

render_header(
    title="Model Performance & Evaluation",
    subtitle="In-depth analysis of trained classifiers, model speeds, and accuracy vectors"
)

# Verify if models are trained and evaluation payload exists
if st.session_state["model_comparison"] is None or not st.session_state["eval_metrics"]:
    st.markdown(
        """
        <div class="glass-card" style="border-left: 5px solid #ef4444;">
            <h4 style="margin-top:0; color:#ef4444;">⚠️ Performance Metrics Unavailable</h4>
            <p>
                There are no model benchmarking results cached in the session state.
            </p>
            <p style="margin-bottom:0;">
                Please navigate to the <b>Model Trainer</b> page and execute the benchmark training pipeline first to populate performance dashboards.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    # Grab metrics from state
    comparison_df = st.session_state["model_comparison"]
    eval_payload = st.session_state["eval_metrics"]
    
    best_name = eval_payload["best_model_name"]
    y_test = eval_payload["y_test"]
    y_pred = eval_payload["y_pred"]
    y_prob = eval_payload["y_prob"]
    cm = eval_payload["confusion_matrix"]
    labels = eval_payload["labels"]
    pos_label = eval_payload["pos_label"]
    
    # Page Layout Tabs
    tab_bench, tab_best = st.tabs([
        "🏆 Algorithmic Benchmarks",
        "🎯 Active Champion Metrics"
    ])
    
    # ------------------ TAB 1: ALGORITHMIC BENCHMARKS ------------------
    with tab_bench:
        st.markdown("### 📊 Cross-Model Comparison")
        st.write(
            "Review the classification metrics (Accuracy, Precision, Recall, F1) "
            "and compute timings across all benchmarked classifiers:"
        )
        
        fig_metrics, fig_time = plot_model_comparison(comparison_df)
        
        st.plotly_chart(fig_metrics, use_container_width=True)
        st.plotly_chart(fig_time, use_container_width=True)
        
    # ------------------ TAB 2: ACTIVE CHAMPION METRICS ------------------
    with tab_best:
        st.markdown(f"### 🎯 Active Classifier: **{best_name}**")
        st.write(
            "The following reports and curves illustrate the diagnostic performance of "
            "the champion model on the holdout test set (20% split):"
        )
        
        # Grid layout for charts
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            try:
                fig_cm = plot_confusion_matrix_heatmap(cm, labels)
                st.plotly_chart(fig_cm, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting confusion matrix: {e}")
                
        with col_c2:
            st.markdown(
                """
                <div class="glass-card" style="margin-top: 1.5rem;">
                    <h4 style="margin-top:0; color:#10b981;">📋 Understanding the Confusion Matrix</h4>
                    <p style="font-size:0.9rem; line-height:1.6; margin-bottom:0;">
                        The confusion matrix compares true classifications (rows) with model predictions (columns):
                    </p>
                    <ul style="font-size:0.85rem; padding-left:1.2rem; line-height:1.6; margin-top:0.5rem; margin-bottom:0;">
                        <li><b>True Negatives (TN):</b> Real articles correctly classified as Real.</li>
                        <li><b>False Positives (FP) [Type I Error]:</b> Real articles incorrectly flagged as Fake.</li>
                        <li><b>False Negatives (FN) [Type II Error]:</b> Fake articles missed and classified as Real.</li>
                        <li><b>True Positives (TP):</b> Fake articles correctly identified as Fake.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown("---")
        st.markdown("### 📈 Diagnostic Performance Curves")
        
        col_curve1, col_curve2 = st.columns(2)
        
        with col_curve1:
            try:
                fig_roc = plot_roc_curve_plotly(y_test, y_prob, pos_label)
                st.plotly_chart(fig_roc, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting ROC curve: {e}")
                
        with col_curve2:
            try:
                fig_pr = plot_pr_curve_plotly(y_test, y_prob, pos_label)
                st.plotly_chart(fig_pr, use_container_width=True)
            except Exception as e:
                st.error(f"Error plotting PR curve: {e}")
                
        st.markdown(
            """
            > [!TIP]
            > - **ROC Curve (Receiver Operating Characteristic)**: Measures the True Positive Rate against the False Positive Rate at various thresholds. The closer the Area Under the Curve (AUC) is to 1.0, the better the model is at separating the two classes.
            > - **Precision-Recall Curve**: Focuses heavily on the positive class ('Fake' news). It is especially useful when checking how well the model detects misinformation while maintaining low false-alarm rates.
            """
        )

# Footer
render_footer()
