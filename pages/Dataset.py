"""
Dataset Explorer Page
Allows users to upload custom datasets, dynamically map columns, inspect structure,
handle missing values, and execute the pre-processing pipeline.
"""

import streamlit as st
import pandas as pd
import os
from utils.helpers import render_header, render_footer
from utils.preprocessing import preprocess_text

render_header(
    title="Dataset Explorer",
    subtitle="Upload, Map, Inspect, and Preprocess News Data"
)

# 1. File Uploading / Selection
st.markdown("### 📂 Data Source Configuration")
col1, col2 = st.columns([2, 1])

uploaded_file = None
use_default = False

with col1:
    uploaded_file = st.file_uploader(
        "Upload a custom dataset (CSV or Excel)", 
        type=["csv", "xlsx"], 
        help="Upload your own social media/news data. Must contain a text column and class labels."
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    default_btn = st.button("Use Default Dataset (6,000 posts) 📄", use_container_width=True)
    if default_btn:
        use_default = True

# Load dataset based on user input
df = None
default_path = os.path.join("data", "fake_news_dataset.xlsx")

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.success(f"Successfully loaded '{uploaded_file.name}'!")
    except Exception as e:
        st.error(f"Error reading file: {e}")
elif use_default or (st.session_state["raw_data"] is not None and not uploaded_file):
    if st.session_state["raw_data"] is not None:
        df = st.session_state["raw_data"]
    elif os.path.exists(default_path):
        try:
            df = pd.read_excel(default_path)
            st.success("Successfully loaded the default Excel dataset!")
        except Exception as e:
            st.error(f"Error reading default dataset: {e}")
    else:
        st.error(f"Default dataset not found at: {default_path}")

if df is not None:
    # Handle columns mapping
    st.markdown("---")
    st.markdown("### 🔍 Column Mapping & Verification")
    
    # Auto-detection helper
    def detect_col(options: list, keywords: list) -> int:
        for i, opt in enumerate(options):
            for kw in keywords:
                if kw in str(opt).lower():
                    return i
        return 0

    all_cols = list(df.columns)
    
    col_layout1, col_layout2, col_layout3 = st.columns(3)
    
    with col_layout1:
        text_col_select = st.selectbox(
            "Text Content Column (Required)", 
            all_cols, 
            index=detect_col(all_cols, ["text", "body", "content", "article"])
        )
        label_col_select = st.selectbox(
            "Classification Label Column (Required)", 
            all_cols, 
            index=detect_col(all_cols, ["label", "class", "target", "category"])
        )
        title_col_select = st.selectbox(
            "Article Title Column", 
            all_cols, 
            index=detect_col(all_cols, ["title", "headline", "subject"])
        )
        
    with col_layout2:
        author_col_select = st.selectbox(
            "Author Column", 
            all_cols, 
            index=detect_col(all_cols, ["author", "writer", "creator"])
        )
        source_col_select = st.selectbox(
            "Publisher / Source Column", 
            all_cols, 
            index=detect_col(all_cols, ["source", "publisher", "domain", "site"])
        )
        date_col_select = st.selectbox(
            "Date Published Column", 
            all_cols, 
            index=detect_col(all_cols, ["date", "time", "published"])
        )

    with col_layout3:
        likes_col_select = st.selectbox(
            "Likes / Upvotes Column", 
            all_cols, 
            index=detect_col(all_cols, ["likes", "upvotes", "reactions"])
        )
        shares_col_select = st.selectbox(
            "Shares / Retweets Column", 
            all_cols, 
            index=detect_col(all_cols, ["shares", "retweets", "reposts"])
        )
        comments_col_select = st.selectbox(
            "Comments / Replies Column", 
            all_cols, 
            index=detect_col(all_cols, ["comments", "replies"])
        )

    # Clean & standardize names based on mappings
    df_mapped = df.copy()
    
    # Check if text and label columns are the same
    if text_col_select == label_col_select:
        st.warning("⚠️ Text column and Label column cannot be identical. Please adjust mapping.")
    else:
        # Create standard column mappings in new df
        mapping_dict = {
            text_col_select: "text",
            label_col_select: "label",
            title_col_select: "title",
            author_col_select: "author",
            source_col_select: "source",
            date_col_select: "date_published"
        }
        
        # Add engagement mappings
        engagement_map = {
            likes_col_select: "likes",
            shares_col_select: "shares",
            comments_col_select: "comments"
        }
        
        # Apply standard column headers
        final_cols = {}
        for original, standard in {**mapping_dict, **engagement_map}.items():
            final_cols[original] = standard
            
        df_standard = df_mapped.rename(columns=final_cols)
        
        # Keep only the mapped columns or keep all and add standards
        df_standard = df_standard[[c for c in df_standard.columns if c in final_cols.values()]]
        
        # Ensure engagement features are numeric
        for col in ["likes", "shares", "comments"]:
            if col in df_standard.columns:
                df_standard[col] = pd.to_numeric(df_standard[col], errors="coerce").fillna(0).astype(int)
        
        # Handle Missing Values gracefully
        df_standard["text"] = df_standard["text"].fillna("").astype(str)
        df_standard["label"] = df_standard["label"].fillna("unknown").astype(str).str.strip().str.lower()
        df_standard["title"] = df_standard["title"].fillna("Untitled").astype(str)
        df_standard["author"] = df_standard["author"].fillna("Unknown").astype(str)
        df_standard["source"] = df_standard["source"].fillna("Unknown").astype(str)
        df_standard["date_published"] = df_standard["date_published"].fillna("").astype(str)

        # Store in session state
        st.session_state["raw_data"] = df_standard

        # 2. Dataset Overview Card
        st.markdown("<br>", unsafe_allow_html=True)
        col_meta1, col_meta2 = st.columns([1, 1])
        
        with col_meta1:
            st.markdown(
                f"""
                <div class="glass-card">
                    <h4 style="margin-top:0; color:#6366f1;">📊 Dataset Properties</h4>
                    <table style="width:100%; border-collapse: collapse;">
                        <tr><td style="padding:4px 0; color:#94a3b8;">Row Count:</td><td style="text-align:right; font-weight:bold;">{len(df_standard):,}</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Original Columns:</td><td style="text-align:right; font-weight:bold;">{len(all_cols)}</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Mapped Columns:</td><td style="text-align:right; font-weight:bold;">{len(df_standard.columns)}</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Duplicate Records:</td><td style="text-align:right; font-weight:bold;">{df_standard.duplicated().sum():,}</td></tr>
                    </table>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        with col_meta2:
            # Check missing values in standard df (should be 0 since we filled/handled them)
            # Let's check original missing fields to show details
            original_missing = df[[text_col_select, label_col_select]].isnull().sum().to_dict()
            missing_text = original_missing.get(text_col_select, 0)
            missing_label = original_missing.get(label_col_select, 0)
            
            st.markdown(
                f"""
                <div class="glass-card">
                    <h4 style="margin-top:0; color:#ef4444;">🛡️ Data Quality Check</h4>
                    <table style="width:100%; border-collapse: collapse;">
                        <tr><td style="padding:4px 0; color:#94a3b8;">Missing Texts (Dropped):</td><td style="text-align:right; font-weight:bold;">{missing_text}</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Missing Labels (Dropped):</td><td style="text-align:right; font-weight:bold;">{missing_label}</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Unique Labels:</td><td style="text-align:right; font-weight:bold;">{df_standard['label'].nunique()} ({', '.join(df_standard['label'].unique())})</td></tr>
                        <tr><td style="padding:4px 0; color:#94a3b8;">Quality Status:</td><td style="text-align:right; font-weight:bold; color:#10b981;">Ready</td></tr>
                    </table>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        # Preview raw data
        st.markdown("### 👁️ Dataset Preview")
        st.dataframe(df_standard.head(10), use_container_width=True)

        # 3. Preprocessing Runner
        st.markdown("---")
        st.markdown("### ⚙️ NLP Text Preprocessing Pipeline")
        st.write(
            "Cleanse the text column using the NLP pipeline. This converts uppercase tokens to lowercase, "
            "strips HTML tags, removes URLs, filters out stopwords, and performs WordNet Lemmatization. "
            "Running this now will speed up training by caching preprocessed data."
        )
        
        is_preprocessed = (
            st.session_state["processed_data"] is not None and 
            len(st.session_state["processed_data"]) == len(df_standard) and
            "clean_text" in st.session_state["processed_data"].columns
        )
        
        if is_preprocessed:
            st.success("✅ Preprocessed text data found in session state.")
            if st.button("Run Preprocessing Pipeline Again 🔄", use_container_width=True):
                is_preprocessed = False
                
        if not is_preprocessed:
            if st.button("Execute Text Preprocessing Pipeline 🚀", use_container_width=True):
                with st.spinner("Executing NLP Pipeline (HTML stripping, Lemmatization, Stopword removal)..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    df_proc = df_standard.copy()
                    
                    # Split data into chunks to update progress bar smoothly
                    num_chunks = 20
                    chunk_size = len(df_proc) // num_chunks
                    if chunk_size == 0:
                        chunk_size = 1
                        num_chunks = len(df_proc)
                        
                    clean_texts = []
                    
                    for i in range(num_chunks):
                        start_idx = i * chunk_size
                        end_idx = min(len(df_proc), (i + 1) * chunk_size)
                        
                        chunk_slice = df_proc["text"].iloc[start_idx:end_idx]
                        cleaned_slice = chunk_slice.apply(preprocess_text).tolist()
                        clean_texts.extend(cleaned_slice)
                        
                        pct = int((i + 1) / num_chunks * 100)
                        progress_bar.progress(pct)
                        status_text.text(f"Processing chunk {i+1} of {num_chunks} ({pct}% complete)...")
                        
                    # Handle any remaining rows
                    if len(clean_texts) < len(df_proc):
                        rem_slice = df_proc["text"].iloc[len(clean_texts):]
                        clean_texts.extend(rem_slice.apply(preprocess_text).tolist())
                        
                    df_proc["clean_text"] = clean_texts
                    
                    # Remove empty processed strings to avoid learning issues
                    df_proc = df_proc[df_proc["clean_text"].str.strip() != ""]
                    
                    st.session_state["processed_data"] = df_proc
                    st.session_state["raw_data"] = df_proc # synchronize clean columns
                    
                    progress_bar.empty()
                    status_text.empty()
                    st.success(f"Processing completed successfully! Preprocessed {len(df_proc):,} posts.")
                    st.rerun()

        # Preview preprocessed tokens side by side if ready
        if st.session_state["processed_data"] is not None and "clean_text" in st.session_state["processed_data"].columns:
            st.markdown("#### Preview of Cleaned Text Tokens")
            st.dataframe(
                st.session_state["processed_data"][["title", "text", "clean_text", "label"]].head(5),
                use_container_width=True
            )
else:
    st.info("💡 Please upload an Excel/CSV file or click 'Use Default Dataset' to get started.")

# Footer
render_footer()
