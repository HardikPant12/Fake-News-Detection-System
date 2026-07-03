"""
Model Trainer Page
Enables model hyperparameter tuning, triggers training benchmarking across 5 classifiers,
identifies the champion model, and serializes artifacts.
"""

import streamlit as st
import pandas as pd
import os
from utils.helpers import render_header, render_footer
from utils.preprocessing import preprocess_text
from utils.training import train_and_compare

render_header(
    title="Model Configuration & Training",
    subtitle="Vectorize features, train multiple classification models, and persist the champion model"
)

# Verify if data is loaded
if st.session_state["raw_data"] is None:
    st.info("💡 Please load a dataset on the 'Dataset Explorer' page first before training models.")
else:
    df = st.session_state["raw_data"]
    
    st.markdown("### ⚙️ Pipeline Hyperparameters")
    
    col_param1, col_param2, col_param3 = st.columns(3)
    
    with col_param1:
        max_feat = st.slider(
            "TF-IDF Max Features", 
            min_value=1000, 
            max_value=15000, 
            value=st.session_state["max_features"],
            step=500,
            help="Limits vocabulary size to top N highest frequency n-grams."
        )
        st.session_state["max_features"] = max_feat
        
    with col_param2:
        min_df_val = st.slider(
            "Minimum Document Frequency (min_df)", 
            min_value=1, 
            max_value=10, 
            value=st.session_state["min_df"],
            step=1,
            help="Ignore terms that appear in fewer than N documents."
        )
        st.session_state["min_df"] = min_df_val
        
    with col_param3:
        max_df_val = st.slider(
            "Maximum Document Frequency (max_df)", 
            min_value=0.5, 
            max_value=1.0, 
            value=st.session_state["max_df"],
            step=0.05,
            help="Ignore terms that appear in more than X% of documents (corpus-specific stopwords)."
        )
        st.session_state["max_df"] = max_df_val

    st.markdown("---")
    st.markdown("### 🤖 Model Benchmarking")
    st.write(
        "Train 5 distinct algorithms and compare their metrics (Accuracy, Precision, Recall, F1, and training/prediction speed):"
    )
    st.markdown(
        """
        1. <b>Logistic Regression</b> (Standard linear baseline)
        2. <b>Multinomial Naive Bayes</b> (Fast, count-probability baseline)
        3. <b>Linear SVM</b> (Optimal high-dimensional hyperplane separation)
        4. <b>Random Forest Classifier</b> (Non-linear decision ensemble)
        5. <b>Gradient Boosting Classifier</b> (Sequential decision tree optimizer)
        """, 
        unsafe_allow_html=True
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Check if data has been preprocessed
    text_col = "text"
    if "clean_text" in df.columns:
        text_col = "clean_text"
        st.success("✅ Preprocessed clean tokens found in the dataset.")
    else:
        st.warning(
            "⚠️ The dataset has not been cleaned yet. Training directly on raw text "
            "will automatically trigger preprocessing, which may take longer."
        )
        
    # Trigger button
    if st.button("Train & Benchmark Models 🚀", use_container_width=True):
        
        # Auto-preprocess on the fly if clean_text is missing
        if "clean_text" not in df.columns:
            with st.status("Preprocessing raw text data...", expanded=True) as status:
                df["clean_text"] = df["text"].apply(preprocess_text)
                df = df[df["clean_text"].str.strip() != ""]
                st.session_state["raw_data"] = df
                status.update(label="Preprocessing completed!", state="complete")
                
        # Perform Training Benchmarking
        with st.status("Benchmarking classifiers (splits, fitting vectorizer, training estimators)...", expanded=True) as status:
            try:
                st.write("Fitting TF-IDF Vectorizer and transforming text data...")
                # Run train and compare function
                comparison_df, eval_payload = train_and_compare(
                    df=df,
                    text_column="clean_text",
                    label_column="label",
                    max_features=st.session_state["max_features"],
                    min_df=st.session_state["min_df"],
                    max_df=st.session_state["max_df"]
                )
                
                st.write("Persisting model evaluation data...")
                # Save into session state
                st.session_state["model_comparison"] = comparison_df
                st.session_state["model"] = eval_payload["model"]
                st.session_state["vectorizer"] = eval_payload["vectorizer"]
                st.session_state["model_name"] = eval_payload["best_model_name"]
                st.session_state["eval_metrics"] = eval_payload
                
                status.update(label="Training and comparison completed!", state="complete")
                st.success(f"🏆 Champion Model Identified: **{eval_payload['best_model_name']}**")
            except Exception as e:
                status.update(label="Training failed due to error.", state="error")
                st.error(f"Error during training pipeline: {e}")
                st.info("Check that labels only contain binary classes (e.g., 'fake' and 'real') and text contains valid entries.")
                
    # Display comparison metrics if already trained
    if st.session_state["model_comparison"] is not None:
        st.markdown("### 🏆 Benchmark Comparison Results")
        
        # Round and format metrics for display
        display_df = st.session_state["model_comparison"].copy()
        for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            display_df[col] = (display_df[col] * 100).map("{:.2f}%".format)
        for col in ["Training Time (s)", "Prediction Time (s)"]:
            display_df[col] = display_df[col].map("{:.4f}s".format)
            
        st.dataframe(display_df, use_container_width=True)
        
        # Highlight champion model card
        best_model_name = st.session_state["model_name"]
        
        # Fetch F1 score of the best model
        metrics_df = st.session_state["model_comparison"]
        best_f1 = metrics_df[metrics_df["Model Name"] == best_model_name]["F1 Score"].values[0] * 100
        best_acc = metrics_df[metrics_df["Model Name"] == best_model_name]["Accuracy"].values[0] * 100
        
        st.markdown(
            f"""
            <div class="glass-card" style="border-left: 5px solid #10b981;">
                <h4 style="margin-top:0; color:#10b981;">🏆 Champion Model Details</h4>
                <p>
                    The <b>{best_model_name}</b> has been selected as the active model because it achieved the 
                    highest F1-Score of <b>{best_f1:.2f}%</b> and classification accuracy of <b>{best_acc:.2f}%</b>.
                </p>
                <p style="font-size:0.85rem; color:#94a3b8; margin-bottom:0;">
                    Model files saved to: <b>models/fake_news_model.pkl</b> and <b>models/vectorizer.pkl</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.info("🎯 Head over to the 'Model Performance' page for detailed classification reports, ROC curves, and confusion matrices, or the 'Real-time Detector' page to test inference!")

# Footer
render_footer()
