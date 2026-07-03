"""
Fake News Detection - Main Application Entrypoint
Configures the multi-page structure, theme styles, session states,
and sidebar page routing.
"""

import streamlit as st
import os
from utils.helpers import init_session_state, apply_custom_css

# Set Streamlit Page Layout
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize default session state values
init_session_state()

# Define the multi-page navigation layout
home_page = st.Page("pages/Home.py", title="Home Dashboard", icon="🏠", default=True)
dataset_page = st.Page("pages/Dataset.py", title="Dataset Explorer", icon="📁")
analytics_page = st.Page("pages/Analytics.py", title="Interactive Analytics", icon="📊")
train_page = st.Page("pages/Train_Model.py", title="Model Trainer", icon="🤖")
predict_page = st.Page("pages/Predict.py", title="Real-time Detector", icon="🔍")
performance_page = st.Page("pages/Model_Performance.py", title="Model Performance", icon="📈")
about_page = st.Page("pages/About.py", title="System Info & Methodology", icon="ℹ️")

# Organize pages in the sidebar
pg = st.navigation({
    "Main Hub": [home_page, dataset_page, analytics_page],
    "ML Engineering": [train_page, performance_page, predict_page],
    "Documentation": [about_page]
})

# Apply global dark SaaS CSS
apply_custom_css()

# Render selected page
try:
    pg.run()
except Exception as e:
    st.error(f"Navigation Error: {e}")
    st.info("Please verify that all page scripts are present in the 'pages/' directory.")
