"""
Model Training and Comparison Module
Provides functions to vectorize text, train multiple classifiers, 
compare metrics, and persist the best-performing model.
"""

import time
import os
from typing import Dict, Any, Tuple, List
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_compare(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    max_features: int = 5000,
    min_df: int = 2,
    max_df: float = 0.95,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Trains and compares multiple machine learning models on the preprocessed dataset.
    Automatically identifies and persists the best performing model based on F1-Score.

    Args:
        df (pd.DataFrame): Dataset containing clean text and labels.
        text_column (str): Name of the preprocessed text column.
        label_column (str): Name of the label column.
        max_features (int): TF-IDF maximum features.
        min_df (int): TF-IDF minimum document frequency.
        max_df (float): TF-IDF maximum document frequency.
        test_size (float): Split ratio for test set.
        random_state (int): Random seed for reproducibility.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: 
            - DataFrame containing comparison metrics for all models.
            - Dictionary of evaluation data for the best model (test sets, predictions, etc.)
    """
    # 1. Clean data: Remove rows where text or label is missing
    df_clean = df.dropna(subset=[text_column, label_column]).copy()
    # Convert label to string and strip
    df_clean[label_column] = df_clean[label_column].astype(str).str.strip().str.lower()
    
    # Identify unique labels
    unique_labels = sorted(df_clean[label_column].unique())
    # Identify positive label for metric calculations
    # Default to 'fake' if present, otherwise alphabetical
    pos_label = "fake" if "fake" in unique_labels else unique_labels[0]
    
    # 2. Train-Test Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df_clean[text_column], 
        df_clean[label_column], 
        test_size=test_size, 
        random_state=random_state,
        stratify=df_clean[label_column]
    )

    # 3. Vectorization (TF-IDF)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df
    )
    
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    # Define models to train
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=random_state, dual=False),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=random_state)
    }

    comparison_results: List[Dict[str, Any]] = []
    trained_estimators: Dict[str, Any] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    test_probabilities: Dict[str, Optional[np.ndarray]] = {}

    # Train and evaluate each model
    for name, clf in models.items():
        # Measure training time
        start_train = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - start_train
        
        # Measure prediction time
        start_pred = time.time()
        y_pred = clf.predict(X_test)
        pred_time = time.time() - start_pred
        
        # Get probabilities for ROC/PR curves
        y_prob = None
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test)
        elif hasattr(clf, "decision_function"):
            # For Linear SVM, decision function scores can act as confidence/probability surrogate
            scores = clf.decision_function(X_test)
            # Normalize to 0-1 range using sigmoid
            y_prob_fake = 1 / (1 + np.exp(-scores))
            # Create a 2D array [prob_real, prob_fake] matching predict_proba output format
            y_prob = np.column_stack([1 - y_prob_fake, y_prob_fake])

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", pos_label=pos_label, zero_division=0
        )
        
        comparison_results.append({
            "Model Name": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "Training Time (s)": train_time,
            "Prediction Time (s)": pred_time
        })
        
        trained_estimators[name] = clf
        test_predictions[name] = y_pred
        test_probabilities[name] = y_prob

    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparison_results)
    
    # Find the best model based on F1 Score
    best_model_idx = comparison_df["F1 Score"].idxmax()
    best_model_name = comparison_df.loc[best_model_idx, "Model Name"]
    best_clf = trained_estimators[best_model_name]
    
    # Save the best model and vectorizer
    model_path = os.path.join(MODELS_DIR, "fake_news_model.pkl")
    vectorizer_path = os.path.join(MODELS_DIR, "vectorizer.pkl")
    
    joblib.dump(best_clf, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    
    # Build detailed evaluation payload for the best model
    best_y_pred = test_predictions[best_model_name]
    best_y_prob = test_probabilities[best_model_name]
    
    # Calculate confusion matrix for the best model
    conf_mat = confusion_matrix(y_test, best_y_pred, labels=unique_labels)
    
    eval_payload = {
        "best_model_name": best_model_name,
        "vectorizer": vectorizer,
        "model": best_clf,
        "y_test": y_test,
        "y_pred": best_y_pred,
        "y_prob": best_y_prob,
        "confusion_matrix": conf_mat,
        "labels": unique_labels,
        "pos_label": pos_label,
        "vectorizer_params": {
            "max_features": max_features,
            "min_df": min_df,
            "max_df": max_df
        }
    }
    
    return comparison_df, eval_payload
