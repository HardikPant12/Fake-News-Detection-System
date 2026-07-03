"""
Application Helper Utilities
Handles layout styling, custom CSS injection, KPI card rendering, 
and Streamlit session state management.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any, Optional

def init_session_state() -> None:
    """
    Initializes default Streamlit session state variables 
    to preserve application state across pages.
    """
    if "raw_data" not in st.session_state:
        st.session_state["raw_data"] = None
    if "processed_data" not in st.session_state:
        st.session_state["processed_data"] = None
    if "model" not in st.session_state:
        st.session_state["model"] = None
    if "vectorizer" not in st.session_state:
        st.session_state["vectorizer"] = None
    if "model_name" not in st.session_state:
        st.session_state["model_name"] = None
    if "model_comparison" not in st.session_state:
        st.session_state["model_comparison"] = None
    if "eval_metrics" not in st.session_state:
        st.session_state["eval_metrics"] = {}
    
    # Configurable Hyperparameters
    if "max_features" not in st.session_state:
        st.session_state["max_features"] = 5000
    if "min_df" not in st.session_state:
        st.session_state["min_df"] = 2
    if "max_df" not in st.session_state:
        st.session_state["max_df"] = 0.95


def apply_custom_css() -> None:
    """
    Injects custom CSS to style the Streamlit interface into a 
    premium dark SaaS-like theme with rounded cards and glassmorphism.
    """
    st.markdown(
        """
        <style>
        /* Base page configuration for Dark Theme */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        
        /* App Background styling */
        .stApp {
            background: linear-gradient(135deg, #0e1117 0%, #151922 100%);
            color: #e2e8f0;
        }
        
        /* Premium Gradient Headers */
        .gradient-header {
            background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
            font-size: 2.8rem;
            margin-bottom: 0.5rem;
            text-align: left;
            animation: fadeIn 1s ease-in-out;
        }
        
        .sub-header {
            color: #94a3b8;
            font-size: 1.15rem;
            margin-bottom: 2rem;
            font-weight: 300;
        }

        /* Glassmorphism Cards */
        .glass-card {
            background: rgba(30, 41, 59, 0.45);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .glass-card:hover {
            transform: translateY(-3px);
            border-color: rgba(99, 102, 241, 0.3);
            box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.1);
        }
        
        /* Dynamic metric cards */
        .metric-container {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        }
        
        .kpi-card {
            flex: 1;
            min-width: 180px;
            background: rgba(30, 41, 59, 0.35);
            border-radius: 12px;
            padding: 1.25rem;
            border-left: 4px solid #6366f1;
            box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.2);
            transition: transform 0.2s ease-in-out;
        }
        
        .kpi-card:hover {
            transform: scale(1.02);
        }
        
        .kpi-card.fake {
            border-left-color: #ef4444;
        }
        
        .kpi-card.real {
            border-left-color: #10b981;
        }
        
        .kpi-card.neutral {
            border-left-color: #3b82f6;
        }
        
        .kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.2rem;
        }
        
        .kpi-label {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        /* Status Badges */
        .status-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            text-align: center;
        }
        
        .status-badge.real {
            background-color: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        
        .status-badge.fake {
            background-color: rgba(239, 68, 68, 0.15);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }
        
        /* Footer styling */
        .custom-footer {
            text-align: center;
            padding: 2rem 0;
            color: #64748b;
            font-size: 0.85rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            margin-top: 4rem;
        }
        
        /* Sidebar styling override */
        [data-testid="stSidebar"] {
            background-color: #090d16;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Input overrides */
        .stTextInput > div > div > input, .stTextArea > div > div > textarea {
            background-color: #1e293b !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 8px !important;
        }
        
        .stButton > button {
            background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.5rem 1.5rem !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
            transition: all 0.2s ease-in-out !important;
        }
        
        .stButton > button:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
        }
        
        /* Custom progress bar wrapper */
        .reliability-bar-container {
            width: 100%;
            background-color: #334155;
            border-radius: 8px;
            margin: 10px 0;
            overflow: hidden;
            height: 12px;
        }
        
        .reliability-bar {
            height: 100%;
            border-radius: 8px;
            transition: width 0.5s ease-in-out;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """
    Renders a unified modern gradient header and sub-header.
    """
    st.markdown(f'<div class="gradient-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{subtitle}</div>', unsafe_allow_html=True)


def render_kpi_cards(
    total: int, fake: int, real: int, avg_words: float, avg_engagement: float
) -> None:
    """
    Renders the KPI overview dashboard widgets using glassmorphic styling.
    """
    st.markdown(
        f"""
        <div class="metric-container">
            <div class="kpi-card neutral">
                <div class="kpi-value">{total:,}</div>
                <div class="kpi-label">Total Articles</div>
            </div>
            <div class="kpi-card fake">
                <div class="kpi-value">{fake:,} ({fake/max(1, total)*100:.1f}%)</div>
                <div class="kpi-label">Fake News</div>
            </div>
            <div class="kpi-card real">
                <div class="kpi-value">{real:,} ({real/max(1, total)*100:.1f}%)</div>
                <div class="kpi-label">Real News</div>
            </div>
            <div class="kpi-card neutral" style="border-left-color: #a855f7;">
                <div class="kpi-value">{avg_words:.1f}</div>
                <div class="kpi-label">Avg Words / Post</div>
            </div>
            <div class="kpi-card neutral" style="border-left-color: #ec4899;">
                <div class="kpi-value">{avg_engagement:,.1f}</div>
                <div class="kpi-label">Avg Engagement</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """
    Renders a custom copyright and tech footer.
    """
    st.markdown(
        """
        <div class="custom-footer">
            Fake News Detection System • Built with Streamlit, Scikit-Learn & Plotly<br>
            Production ML Pipeline & Explainable AI Engine
        </div>
        """,
        unsafe_allow_html=True,
    )
