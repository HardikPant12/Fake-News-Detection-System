# Fake News Detection on Social Media using NLP & Machine Learning

An end-to-end, production-grade Natural Language Processing (NLP) and Machine Learning application designed to classify news articles and social media posts as **Fake** or **Real**. Featuring an interactive analytics dashboard, multi-model algorithmic benchmarking, and local model-agnostic feature perturbation calculations for real-time **Explainable AI (XAI)** predictions.

---

## 🛡️ Project Overview

Misinformation and clickbait on social media present a significant challenge to modern information ecosystems. This project delivers a self-contained, fact-checking workspace that replaces arbitrary text classifications with transparent, explainable machine learning predictions. 

By analyzing semantic patterns and linguistic sensationalism markers (such as capitalization rates, punctuation clusters, and word distributions), this application equips users with a confidence-scored verdict and a local explanation ranking exactly which words drove the classification.

---

## 🏗️ Software Architecture

The application adheres to clean architecture guidelines, separating data preprocessing, model benchmarking, real-time inference, and user interface rendering into dedicated, single-responsibility modules.

```
FakeNewsDetection/
│
├── app.py                      # Main entrypoint, configures page routing
├── requirements.txt            # Python library dependencies
├── README.md                   # System documentation
│
├── data/
│      fake_news_dataset.xlsx   # Spreadsheet containing 6,000 posts
│
├── models/
│      fake_news_model.pkl      # Serialized champion classifier (joblib)
│      vectorizer.pkl           # Serialized TF-IDF feature extractor (joblib)
│
├── utils/
│      preprocessing.py         # Text cleaning and lemmatization pipeline
│      training.py              # Multi-classifier training and comparison
│      prediction.py            # Real-time inference and Explainable AI (XAI)
│      visualization.py         # Dark-themed Plotly charts & WordClouds
│      helpers.py               # Custom SaaS CSS and session state management
│
└── pages/
       Home.py                  # System introduction, live KPIs
       Dataset.py               # Uploader, dynamic column mapping, quality checks
       Analytics.py             # Overlaid histograms, monthly trends, word clouds, n-grams
       Train_Model.py           # Hyperparameter configs, training execution
       Predict.py               # Real-time inference, reliability meters, XAI bar charts
       Model_Performance.py     # Benchmarking reports, ROC/PR curves, confusion matrices
       About.py                 # Theoretical background, architectural flows
```

---

## 🚀 Key Features

1. **Robust Text Preprocessing Pipeline**: A reusable single-function pipeline utilizing NLTK that strips HTML tags, filters URLs, emojis, and numbers, removes English stopwords, and performs WordNet Lemmatization to extract standardized base tokens.
2. **Dynamic Column Mapping**: An upload dashboard that parses any custom CSV or Excel file, allowing users to select and map matching column headers dynamically if they differ from default names.
3. **Exploratory Data Analysis (EDA)**: Interactive, dark-themed Plotly dashboards summarizing class divisions, publication trends over time, metadata correlations, stacked author/source frequencies, side-by-side word clouds, and adjustable sequence N-grams (Unigrams, Bigrams, Trigrams).
4. **Algorithmic Benchmarking (Model Trainer)**: Fits and tracks 5 distinct classifiers (Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, and Gradient Boosting). It reports benchmarking metrics (Accuracy, Precision, Recall, F1) alongside training and inference timings, automatically selecting the best-performing model (by F1-score) as the active champion.
5. **Model-Agnostic Explainable AI (XAI)**: Utilizes a custom **Leave-One-Out (LOO) Local Perturbation Analysis** on real-time text input. By calculating the shift in prediction probability when individual tokens are omitted, the app ranks and plots exactly which words pushed the model toward its verdict.
6. **Multi-Factor Reliability Score**: An estimated credibility percentage (0–100%) computed by combining the classifier's statistical confidence with penalties for clickbait capitals, sensational punctuation (`!`, `?`), and short, unverifiable content.
7. **Premium SaaS User Interface**: Styled using a custom glassmorphism theme, unified CSS card components, gradient headers, loading indicators, and dark-themed visualization layouts.

---

## 🧪 Technology Stack

* **Programming Language**: Python 3.9+
* **Data Processing**: Pandas, NumPy, OpenPyXL
* **Natural Language Processing**: NLTK (WordNet, Stopwords)
* **Machine Learning**: Scikit-Learn (TF-IDF Vectorizer, Logistic Regression, Naive Bayes, LinearSVC, RandomForest, GradientBoosting)
* **Visualizations**: Plotly (Express & Graph Objects), WordCloud, Matplotlib
* **Serialization**: Joblib
* **User Interface**: Streamlit (v1.31.0+ navigation structure)

---

## ⚙️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone <repository_url>
   cd FakeNewsDetection
   ```

2. **Create and Activate a Virtual Environment** (Recommended):
   ```bash
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## 🔍 Pipeline Details & Algorithms

### 1. Preprocessing & Feature Extraction
Before model training, text is converted into clean lemmas and vectorized using **TF-IDF**:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
* **Term Frequency (TF)**: Dense count of term $t$ in document $d$.
* **Inverse Document Frequency (IDF)**: Logarithmic scaling of term rarity across all documents $D$. It down-weights general language terms and highlights highly discriminative topic keywords.

### 2. Leave-One-Out (LOO) Perturbation
The local Explainable AI engine determines word-level influence by evaluating:
$$\Delta P(w) = P(C \mid D) - P(C \mid D \setminus \{w\})$$
Where:
* $P(C \mid D)$ is the baseline probability of predicted class $C$ given the document $D$.
* $P(C \mid D \setminus \{w\})$ is the probability of class $C$ when word $w$ is excluded.
* A high $\Delta P(w)$ indicates that including word $w$ strongly supports the model's verdict. A negative value suggests the word opposes the verdict.

---

## 📈 Future Scope

* **Transformer models (Deep Learning)**: Integrating BERT, RoBERTa, or fine-tuned LLMs via HuggingFace for advanced context-aware representations.
* **Multi-lingual support**: Expanding preprocessing rules to clean Spanish, French, and other global languages.
* **Real-time API integration**: Wrapping the prediction and XAI modules in a FastAPI server to provide prediction endpoints for browser extensions or chatbot integrations.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more details.
