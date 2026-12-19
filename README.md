<div>

# 📰 Fake News Detection System

\<p align="center">   \<strong>Machine Learning-Based News Classification Desktop Application\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10+-blue?logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/GUI-Tkinter-orange](https://img.shields.io/badge/GUI-Tkinter-orange)" />   \<img src="[https://img.shields.io/badge/NLP-TF--IDF-blueviolet](https://img.shields.io/badge/NLP-TF--IDF-blueviolet)" />   \<img src="[https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite\&logoColor=white)" /> \</p>

</div>

---

## 📌 Overview

The **Fake News Detection System** is a Python-based desktop application that uses Natural Language Processing (NLP) and machine learning to classify news headlines and articles as:

- \<badge color="success">Potentially Real\</badge>
- \<badge color="danger">Potentially Fake\</badge>

Built with **Python, Tkinter, and scikit-learn**, the application analyzes linguistic patterns learned from a training dataset to identify similarities with previously observed news content.

It supports headline analysis, full-article classification, CSV batch processing, prediction explanations, model comparisons, analytics, and PDF/CSV reporting.

> ⚠️ **Important Disclaimer**
>
> This application identifies language patterns learned from a training dataset. It does **not** independently verify facts, investigate sources, or establish whether a news article is true or false.
>
> A prediction is not proof that an article is fake or real. Model confidence is not the probability that an article is true or false.
>
> Always verify important claims using independent fact-checkers and reliable sources.

---

## ✨ Key Features

| Feature                  | Description                                                                       |
| ------------------------ | --------------------------------------------------------------------------------- |
| 📰 Headline Analysis     | Analyze news headlines independently                                              |
| 📄 Full Article Analysis | Classify complete articles using headline and article text                        |
| 📂 TXT File Upload       | Load article content from local text files                                        |
| 📊 CSV Batch Analysis    | Analyze multiple articles with configurable column mapping and chunked reading    |
| 🤖 Model Comparison      | Compare eight machine learning algorithms using consistent evaluation methodology |
| 🎯 Model Selection       | Select the best model using cross-validated macro F1-score                        |
| 📈 Confidence Estimates  | Display confidence only for models that support genuine probability estimates     |
| 🔍 Explainability        | Show influential n-grams, highlighted text, and global top features               |
| 🗂️ Prediction History   | SQLite-powered search, filtering, sorting, deletion, and export                   |
| 🔒 Privacy Controls      | Option to avoid storing article text in prediction history                        |
| 📊 Analytics Dashboard   | Ten Matplotlib charts for dataset, predictions, and model performance             |
| 📄 PDF Reports           | Generate reports using ReportLab                                                  |
| 📑 CSV Reports           | Export predictions and analysis results                                           |
| 🔎 Fact-Checking Links   | Open external fact-checking resources only when selected by the user              |

**Privacy:** Article text is processed locally and is not sent outside the computer by the application. External fact-checking links are opened only when clicked.

---

## 🛠️ Technologies Used

| Technology   | Purpose                             |
| ------------ | ----------------------------------- |
| Python 3.10+ | Core programming language           |
| Tkinter      | Desktop graphical user interface    |
| Pandas       | Dataset handling and CSV processing |
| NumPy        | Numerical computation               |
| scikit-learn | Machine learning and NLP pipelines  |
| Matplotlib   | Analytics and visualizations        |
| Pillow       | Image and icon handling             |
| Joblib       | Model serialization                 |
| ReportLab    | PDF report generation               |
| SQLite3      | Local prediction history database   |

### Development & Testing Environment

| Component    | Version |
| ------------ | ------- |
| Python       | 3.12    |
| Pandas       | 3.0     |
| scikit-learn | 1.9     |
| Matplotlib   | 3.11    |
| ReportLab    | 5.0     |

---

## 🧠 Natural Language Processing (NLP)

The system uses text preprocessing and TF-IDF feature extraction to convert news content into numerical representations that machine learning classifiers can analyze.

### Text Preprocessing

The preprocessing pipeline includes:

- Lowercasing
- HTML tag removal
- URL removal
- Whitespace normalization
- Unicode normalization
- Preservation of punctuation such as `!` and `?`
- Stop-word retention by default, with optional configuration
- No stemming

### Wire-Service Dateline Removal

Wire-agency datelines such as:

```text
WASHINGTON (Reuters) -
```

are stripped by default.

This helps prevent the model from relying on source-specific shortcuts found in the ISOT dataset that could artificially inflate evaluation scores.

### TF-IDF Feature Extraction

The primary text representation uses:

| Parameter          | Configuration  |
| ------------------ | -------------- |
| Feature Extraction | TF-IDF         |
| N-gram Range       | Word 1–2 grams |
| Maximum Features   | 50,000         |
| Term Frequency     | Sublinear TF   |
| Character N-grams  | Optional       |

### Unified NLP Pipeline

The text cleaner, vectorizer, and classifier are saved together as **one machine learning pipeline**.

```text
       News Headline / Article
                 │
                 ▼
          Text Cleaning
                 │
                 ▼
       Unicode Normalization
                 │
                 ▼
       Dateline / URL Removal
                 │
                 ▼
          TF-IDF Vectorizer
                 │
                 ▼
       Machine Learning Model
                 │
                 ▼
       News Classification
                 │
                 ▼
      Potentially Real / Fake
```

The vectorizer is fitted on the training split only, preventing information leakage. Training and prediction use the same preprocessing pipeline.

---

## 🤖 Machine Learning Models

The application compares eight machine learning algorithms:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Bernoulli Naive Bayes
4. Linear Support Vector Machine
5. Passive Aggressive Classifier
6. Random Forest
7. Decision Tree
8. SGD Classifier

### Model Selection Strategy

The best model is selected using **3-fold cross-validated macro F1-score** on a training sample.

Model selection does not use held-out test accuracy.

### Training Configuration

| Parameter          | Configuration                   |
| ------------------ | ------------------------------- |
| Train/Test Split   | Stratified 80/20                |
| Random State       | 42                              |
| Duplicate Handling | De-duplication before splitting |
| Cross-Validation   | 3-Fold                          |
| Selection Metric   | Macro F1-score                  |
| Feature Extraction | TF-IDF                          |
| Model Persistence  | Joblib                          |

### Evaluation Metrics

The held-out test set is used to calculate:

- Accuracy
- Macro Precision
- Weighted Precision
- Macro Recall
- Weighted Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix
- Classification Report
- ROC-AUC using probability or decision-margin scores

**Important:** Evaluation scores describe performance on the selected dataset. They do not guarantee generalization to other sources, topics, languages, or time periods.

---

## 🎯 Prediction & Confidence

The application supports different prediction capabilities depending on the selected model.

### Probability-Supported Models

The following models provide probability estimates in this application:

- Logistic Regression
- Naive Bayes
- Random Forest
- Decision Tree
- SGD Classifier

### Models Without Probability Estimates

For the following models, the application does not fabricate probability values:

- Linear SVM
- Passive Aggressive Classifier

Where genuine probabilities are available, the application displays model confidence.

> **Important:** Model confidence represents the model's estimated confidence in its learned classification, not the probability that the news article is factually true or false.

---

## 🔍 Explainability

The system provides interpretable information about the text patterns influencing classification.

### Local Explanations

For individual predictions, the application can display:

- Influential n-grams
- Highlighted text
- Text patterns associated with the predicted class

### Global Feature Importance

The application also displays globally influential text features to help understand patterns learned by the model.

**Important:** These features are statistical associations learned from the dataset. They are not evidence that an article is true, false, misleading, or fabricated.

---

## 📊 Dashboard & Analytics

The application includes a dashboard for monitoring predictions and exploring model behavior.

### Dashboard

- Total prediction count
- Potentially Real count
- Potentially Fake count
- Recent prediction history
- Model information
- Dataset summary

### Analytics Dashboard

Ten Matplotlib charts provide insights into the dataset, prediction history, and model evaluation.

The analytics module separates dataset statistics from application-generated prediction statistics to avoid confusing the two.

---

## 🗂️ Prediction History & Privacy

The system uses **SQLite3** to store prediction records locally.

Available operations include:

- Search prediction records
- Filter predictions
- Sort records
- View prediction details
- Delete individual records
- Export prediction history
- Control whether article text is stored

### Privacy Option

A privacy setting allows users to avoid storing article text in prediction history.

This provides a way to retain prediction records without keeping the full submitted article content.

---

## 📂 Batch Article Analysis

The application supports CSV-based batch processing for analyzing multiple news articles.

### Batch Analysis Workflow

1. Open **Batch Article Analysis**.
2. Select a CSV file.
3. Configure the headline and article text column mapping.
4. Optionally map a label column for retrospective evaluation.
5. Start the analysis.
6. Review the classification results.
7. Export the results as CSV or PDF.

The CSV reader supports chunked processing to handle larger datasets more efficiently.

**Note:** An optional label column is used only for retrospective checking. It is not used as an input feature for prediction.

---

## 📄 Reports & Export

The application provides reporting tools for reviewing model and prediction results.

| Report                 | Format                    |
| ---------------------- | ------------------------- |
| Prediction History     | CSV                       |
| Batch Analysis Results | CSV / PDF                 |
| Model Performance      | PDF                       |
| Classification Report  | PDF / CSV where supported |
| Analytics Reports      | PDF                       |

PDF reports are generated using **ReportLab**.

---

## 📁 Project Structure

```text
Fake-News-Detection-System/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── News Dataset Files
│
├── models/
│   ├── fake_news_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── model_metrics.json
│   ├── model_config.json
│   └── candidates/
│
├── database/
│   └── fake_news_history.db
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── text_preprocessing.py
│   ├── feature_extraction.py
│   ├── train_model.py
│   ├── prediction.py
│   ├── batch_analysis.py
│   ├── explainability.py
│   ├── database.py
│   ├── analytics.py
│   ├── report_generator.py
│   ├── validation.py
│   └── services/
│
├── gui/
│   ├── app.py
│   ├── dashboard.py
│   ├── news_detection.py
│   ├── batch_analysis.py
│   ├── prediction_history.py
│   ├── dataset_explorer.py
│   ├── model_performance.py
│   ├── analytics_page.py
│   ├── reports.py
│   ├── settings.py
│   ├── about.py
│   ├── styles.py
│   └── widgets/
│
├── assets/
│
├── reports/
│
├── logs/
│
└── tests/
```

---

## 📰 How to Use the Application

### 1. Headline Analysis

1. Open **News Detection**.
2. Select **Headline Only**.
3. Enter a headline containing at least three words.
4. Click **Analyze News**.
5. Review the classification and available explanation.

### 2. Full Article Analysis

1. Open **News Detection**.
2. Select **Full Article**.
3. Paste the headline and article text.
4. Ensure the article contains at least 20 words.
5. Alternatively, use **Load TXT File**.
6. Click **Analyze News**.

### 3. CSV Batch Analysis

1. Open **Batch Article Analysis**.
2. Browse and select a CSV file.
3. Configure the headline and article text columns.
4. Optionally select a label column for retrospective checking.
5. Click **Analyze**.
6. Review and export the classification results.

---

## ⚠️ Known Limitations

- The model learns stylistic and topical patterns from a particular training dataset.
- The dataset primarily represents US political news from 2015–2018.
- The system does not independently verify facts or check article sources.
- Satire, opinion pieces, new events, and unfamiliar topics may be misclassified.
- Predictions may be unreliable for other regions, including Bangladesh.
- The application currently supports English-language analysis only.
- Headline-only predictions are less reliable because training used both headline and article text.
- Tree-based model explanations do not provide directional feature contributions.
- Model confidence must not be interpreted as factual probability.

### Bangladesh News Verification

For Bangladesh-related fact-checking, consider independent resources such as:

- [Rumor Scanner](https://rumorscanner.com/)

Always check the original reporting and corroborate important claims with multiple reliable sources.

---

## 🔮 Future Improvements

- [ ] Add calibrated probability estimates for SVM.
- [ ] Develop multilingual NLP support.
- [ ] Integrate Bangla-language news classification.
- [ ] Explore transformer-based models.
- [ ] Add source-credibility features.
- [ ] Add optional URL fetching with explicit user consent.
- [ ] Integrate real fact-checking APIs.
- [ ] Improve explainability and model interpretation.
- [ ] Expand datasets across countries, topics, and time periods.

---

## ⚖️ Disclaimer

This project is intended for **educational, research, and preliminary news-screening purposes only**.

It identifies text patterns learned from a training dataset and does not establish the factual accuracy of news content.

Never use its predictions as the sole basis for deciding whether an article, headline, claim, or source is trustworthy. Always verify information using independent fact-checkers and reliable sources.

---


## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>
