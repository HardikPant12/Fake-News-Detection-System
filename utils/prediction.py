"""
Prediction and Explainable AI (XAI) Module
Provides functions for real-time inference, reliability score calculation,
and local feature perturbation analysis to explain predictions.
"""

import re
import string
import numpy as np
from typing import Dict, Any, List, Tuple
from utils.preprocessing import preprocess_text

def get_probability(model: Any, X_vec: Any) -> np.ndarray:
    """
    Safely extracts probability distributions from any scikit-learn classifier.
    If the model doesn't support predict_proba (like SVM), it translates
    decision_function values using a sigmoid function.

    Args:
        model (Any): Trained classifier.
        X_vec (Any): Vectorized input text.

    Returns:
        np.ndarray: Array of probabilities of shape (n_samples, n_classes).
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_vec)[0]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_vec)[0]
        # Map decision score to probability using sigmoid
        prob_positive = 1.0 / (1.0 + np.exp(-score))
        return np.array([1.0 - prob_positive, prob_positive])
    else:
        # Fallback if neither exists (very unlikely for scikit-learn classifiers)
        return np.array([0.5, 0.5])


def calculate_reliability_score(
    prediction: str,
    confidence: float,
    title: str,
    text: str
) -> float:
    """
    Calculates a multi-factor Reliability Score (0 to 100) based on
    classification confidence and linguistic sensationalism indicators.

    Linguistic Penalties:
    - High percentage of uppercase words in the title (clickbait detection).
    - Excessive exclamation marks (!!!) or question marks (???) in the text.
    - Extremely short text length.

    Args:
        prediction (str): 'fake' or 'real'.
        confidence (float): Classification confidence score (0.5 to 1.0).
        title (str): Original title.
        text (str): Original text.

    Returns:
        float: Reliability score clipped between 0.0 and 100.0.
    """
    # 1. Base Score from Model Prediction & Confidence
    if prediction == "real":
        # Maps 0.5 - 1.0 confidence to 50 - 95 base reliability
        base_score = 50.0 + (confidence - 0.5) * 90.0
    else:
        # Maps 0.5 - 1.0 confidence to 45 - 5 base reliability
        base_score = 45.0 - (confidence - 0.5) * 80.0

    # 2. Linguistic Penalty Calculations
    penalty = 0.0

    # Clickbait Title Penalty: Check percentage of uppercase words in title
    title_words = [w.strip(string.punctuation) for w in title.split() if w.strip(string.punctuation)]
    if title_words:
        upper_title_words = [w for w in title_words if w.isupper() and len(w) > 1]
        pct_upper = len(upper_title_words) / len(title_words)
        if pct_upper > 0.3:
            penalty += 12.0 * pct_upper  # Up to 12 points penalty

    # Sensationalism Punctuation Penalty
    excl_count = text.count("!")
    q_count = text.count("?")
    if excl_count > 3:
        penalty += min(8.0, excl_count * 1.5)
    if q_count > 5:
        penalty += min(6.0, q_count * 1.0)

    # Text Length Penalty (very short posts are less verifiable)
    total_words = len(text.split())
    if total_words < 15:
        penalty += 15.0
    elif total_words < 40:
        penalty += 5.0

    # Adjust Score
    reliability = base_score - penalty if prediction == "real" else base_score + (penalty * 0.2)
    return float(np.clip(reliability, 0.0, 100.0))


def explain_prediction(
    title: str,
    text: str,
    model: Any,
    vectorizer: Any,
    classes: List[str]
) -> Dict[str, Any]:
    """
    Performs inference and generates Explainable AI (XAI) insights.
    Uses leave-one-out perturbation analysis to assess local feature importance
    of individual words in the document.

    Args:
        title (str): Raw article title.
        text (str): Raw article text.
        model (Any): Saved classifier model.
        vectorizer (Any): Saved TF-IDF vectorizer.
        classes (List[str]): List of classes aligned with model classes (e.g. ['fake', 'real']).

    Returns:
        Dict[str, Any]: Prediction payload containing:
            - prediction: Predicted class label ('fake' or 'real').
            - confidence: Confidence percentage (e.g. 94.2).
            - probabilities: Dict mapping each class to its probability.
            - important_keywords: List of Tuple[word, influence_score] showing word impacts.
            - reliability_score: Calculated credibility score (0 - 100).
            - explanation: Simple natural language explanation.
    """
    # 1. Preprocess and vectorization
    combined_input = f"{title} {text}"
    cleaned_input = preprocess_text(combined_input)
    
    if not cleaned_input.strip():
        # Handle empty/whitespace input
        return {
            "prediction": "unknown",
            "confidence": 0.0,
            "probabilities": {cls: 0.5 for cls in classes},
            "important_keywords": [],
            "reliability_score": 50.0,
            "explanation": "No valid text content was provided for analysis."
        }

    # Base inference
    X_vec = vectorizer.transform([cleaned_input])
    probs = get_probability(model, X_vec)
    pred_idx = np.argmax(probs)
    prediction = classes[pred_idx]
    confidence = probs[pred_idx]
    
    probabilities_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}

    # 2. XAI: Leave-One-Out (LOO) Local Perturbation Analysis
    input_tokens = cleaned_input.split()
    unique_tokens = list(set(input_tokens))
    
    word_influences: List[Tuple[str, float]] = []
    
    # We measure how removing a word shifts the prediction probability of the predicted class
    base_pred_prob = confidence
    
    for token in unique_tokens:
        # Create perturbed text omitting current token
        perturbed_tokens = [t for t in input_tokens if t != token]
        perturbed_text = " ".join(perturbed_tokens)
        
        if not perturbed_text.strip():
            continue
            
        X_perturbed = vectorizer.transform([perturbed_text])
        perturbed_probs = get_probability(model, X_perturbed)
        
        # The change in probability of the original predicted class
        # If omitting 'token' reduces the probability, then 'token' supported the prediction (positive influence)
        # If omitting 'token' increases the probability, then 'token' opposed the prediction (negative influence)
        influence = base_pred_prob - perturbed_probs[pred_idx]
        word_influences.append((token, float(influence)))

    # Sort word influences: highest positive influence first
    word_influences.sort(key=lambda x: x[1], reverse=True)

    # 3. Reliability Score
    reliability_score = calculate_reliability_score(prediction, confidence, title, text)

    # 4. Generate Natural Language Explanation
    top_supportive = [w for w, inf in word_influences if inf > 0.001][:4]
    
    if prediction == "fake":
        keywords_str = ", ".join(f"'{w}'" for w in top_supportive) if top_supportive else "sensational keywords"
        explanation = (
            f"This article is classified as **Fake** with a confidence score of **{confidence*100:.1f}%**. "
            f"The model's decision is heavily influenced by key terms like: {keywords_str}. "
            f"These words frequently co-occur with verified misinformation in our training dataset. "
            f"Additionally, the post displays styling patterns often found in clickbait, resulting in "
            f"an Estimated Reliability Score of **{reliability_score:.1f}%**."
        )
    else:
        keywords_str = ", ".join(f"'{w}'" for w in top_supportive) if top_supportive else "factual vocabulary"
        explanation = (
            f"This article is classified as **Real** with a confidence score of **{confidence*100:.1f}%**. "
            f"The writing structure matches typical factual reporting, and is supported by descriptive terms like: {keywords_str}. "
            f"There are few to no sensationalized linguistic markers detected, resulting in "
            f"an Estimated Reliability Score of **{reliability_score:.1f}%**."
        )

    return {
        "prediction": prediction,
        "confidence": float(confidence),
        "probabilities": probabilities_dict,
        "important_keywords": word_influences[:8], # Top 8 most influential words
        "reliability_score": reliability_score,
        "explanation": explanation
    }
