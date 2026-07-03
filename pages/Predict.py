"""
Predict Page
Handles real-time inference, loads saved models from disk, displays colored classification cards,
and visualizes Explainable AI keyword impacts and reliability meters.
"""

import streamlit as st
import os
import joblib
import pandas as pd
import plotly.express as px
from utils.helpers import render_header, render_footer
from utils.prediction import explain_prediction

render_header(
    title="Real-time Detector",
    subtitle="Submit news/social media articles for classification and Explainable AI analysis"
)

# Helper function to load models from files
def load_saved_models() -> bool:
    model_path = os.path.join("models", "fake_news_model.pkl")
    vectorizer_path = os.path.join("models", "vectorizer.pkl")
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            st.session_state["model"] = joblib.load(model_path)
            st.session_state["vectorizer"] = joblib.load(vectorizer_path)
            
            # Identify model name from object type
            model_type = type(st.session_state["model"]).__name__
            st.session_state["model_name"] = model_type
            return True
        except Exception:
            return False
    return False

# Ensure model is active
model_ready = st.session_state["model"] is not None and st.session_state["vectorizer"] is not None

if not model_ready:
    # Try loading from disk
    model_ready = load_saved_models()

if not model_ready:
    st.markdown(
        """
        <div class="glass-card" style="border-left: 5px solid #ef4444;">
            <h4 style="margin-top:0; color:#ef4444;">⚠️ Model Not Loaded</h4>
            <p>
                No active classification engine was found in memory or stored in the <code>models/</code> directory.
            </p>
            <p style="margin-bottom:0;">
                Please navigate to the <b>Model Trainer</b> page to compile and benchmark your NLP pipeline before attempting real-time inference.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    # UI Layout
    st.markdown("### 📝 Enter Article Content")
    
    # Input Form
    with st.form("prediction_form"):
        title_input = st.text_input(
            "Article Title", 
            placeholder="e.g. BREAKING: President secret meeting exposed...",
            help="Adding the title is recommended, as the title is checked for sensationalized upper-case styling."
        )
        
        text_input = st.text_area(
            "Article Text Content", 
            height=200, 
            placeholder="e.g. The president was seen at a secret meeting with unidentified individuals last night...",
            help="Paste the full body text of the article or post here."
        )
        
        submit_btn = st.form_submit_button("Analyze Content 🔍")
        
    if submit_btn:
        if not text_input.strip():
            st.error("❌ Content body is empty! Please write or paste the article text to analyze.")
        else:
            with st.spinner("Processing text and running explainable classification..."):
                # Run inference
                clf = st.session_state["model"]
                vec = st.session_state["vectorizer"]
                
                # Fetch class names from model
                # Standard scikit-learn models expose them in classes_
                if hasattr(clf, "classes_"):
                    classes = list(clf.classes_)
                else:
                    classes = ["fake", "real"]
                    
                result = explain_prediction(
                    title=title_input,
                    text=text_input,
                    model=clf,
                    vectorizer=vec,
                    classes=classes
                )
                
                prediction = result["prediction"]
                confidence = result["confidence"]
                reliability = result["reliability_score"]
                explanation = result["explanation"]
                keywords = result["important_keywords"]
                
                # RENDER RESULTS
                st.markdown("---")
                st.markdown("### 🛡️ Analysis Report")
                
                col_res1, col_res2 = st.columns([3, 2], gap="large")
                
                with col_res1:
                    # Result Card
                    if prediction == "real":
                        card_style = "border-left: 6px solid #10b981;"
                        header_text = "<span class='status-badge real'>Credible / Real</span>"
                    else:
                        card_style = "border-left: 6px solid #ef4444;"
                        header_text = "<span class='status-badge fake'>Unreliable / Fake</span>"
                        
                    st.markdown(
                        f"""
                        <div class="glass-card" style="{card_style}">
                            <div style="margin-bottom:0.8rem;">{header_text}</div>
                            <h3 style="margin-top:0; margin-bottom:0.7rem; color:#ffffff;">Classification Verdict</h3>
                            <p style="font-size:1.05rem; line-height:1.6; margin-bottom:1rem;">
                                {explanation}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # Reliability Score Meter
                    # Set bar color
                    bar_color = "#ef4444" if prediction == "fake" else "#10b981"
                    if prediction == "real" and reliability < 70:
                        bar_color = "#f59e0b" # Orange/Amber for suspect real
                        
                    st.markdown(
                        f"""
                        <div class="glass-card">
                            <h4 style="margin-top:0; color:#3b82f6; margin-bottom:0.2rem;">🛡️ Estimated Reliability Score: {reliability:.1f}%</h4>
                            <p style="font-size:0.85rem; color:#94a3b8; margin-bottom:0.8rem;">
                                Calculated using classification confidence adjusted for capitalizations, sensationalism, and text characteristics.
                            </p>
                            <div class="reliability-bar-container">
                                <div class="reliability-bar" style="width: {reliability}%; background-color: {bar_color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                with col_res2:
                    # Class Probability Pie/Donut Chart
                    probs_df = pd.DataFrame([
                        {"Class": c.capitalize(), "Probability": result["probabilities"][c]}
                        for c in result["probabilities"]
                    ])
                    
                    fig_probs = px.pie(
                        probs_df, 
                        values="Probability", 
                        names="Class", 
                        hole=0.4,
                        color="Class",
                        color_discrete_map={"Fake": "#ef4444", "Real": "#10b981"},
                    )
                    
                    # Style chart
                    fig_probs.update_layout(
                        showlegend=False,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#e2e8f0", "family": "Outfit"},
                        height=220,
                        margin={"t": 20, "b": 20, "l": 20, "r": 20}
                    )
                    fig_probs.update_traces(
                        textinfo="percent+label",
                        marker=dict(line=dict(color="#0e1117", width=2))
                    )
                    
                    st.markdown(
                        """
                        <div class="glass-card" style="padding-bottom:0.5rem;">
                            <h4 style="margin-top:0; margin-bottom:0; text-align:center; color:#ffffff;">Prediction Probability</h4>
                        """,
                        unsafe_allow_html=True
                    )
                    st.plotly_chart(fig_probs, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                # XAI Section: Keyword influences
                st.markdown("### 🔤 Explainable AI: Word-level Influences")
                st.write(
                    "The chart below shows which words in the document pushed the model's decision. "
                    "Positive values indicate the word supported the final verdict; negative values represent words that opposed it."
                )
                
                if not keywords:
                    st.info("No significant keywords were identified during the perturbation analysis.")
                else:
                    # Create word impact dataframe
                    kw_df = pd.DataFrame(keywords, columns=["Word", "Influence"])
                    
                    # Normalize / scale influence to percentage shifts for easier reading
                    kw_df["Impact Score"] = kw_df["Influence"] * 100
                    
                    # Sort for plotting
                    kw_df = kw_df.sort_values(by="Impact Score", ascending=True)
                    
                    # Add colors based on positive/negative impact
                    # A positive impact supports the predicted label.
                    kw_df["Supporting Verdict"] = kw_df["Impact Score"] > 0
                    
                    color_seq = ["#10b981" if p else "#ef4444" for p in kw_df["Supporting Verdict"]]
                    
                    fig_kw = px.bar(
                        kw_df,
                        x="Impact Score",
                        y="Word",
                        orientation="h",
                        labels={"Impact Score": "Probability Shift Contribution (%)", "Word": "Key Word"},
                        color="Supporting Verdict",
                        color_discrete_map={True: "#10b981", False: "#ef4444"}
                    )
                    
                    fig_kw.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#e2e8f0", "family": "Outfit"},
                        showlegend=False,
                        margin={"t": 20, "b": 20, "l": 20, "r": 20},
                        xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
                        yaxis=dict(gridcolor="rgba(255,255,255,0.07)")
                    )
                    
                    st.plotly_chart(fig_kw, use_container_width=True)
                    
                    st.markdown(
                        """
                        > [!NOTE]
                        > **How to read this chart**: Positive percentages show how much the model's confidence in the predicted class 
                        > would drop if that specific word was omitted. It identifies the crucial semantic features driving the classification.
                        """
                    )

# Footer
render_footer()
