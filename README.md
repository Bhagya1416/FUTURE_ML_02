# Support Ticket Classification & Prioritization System

## Overview

This project is a Machine Learning and Natural Language Processing (NLP) solution designed to automatically classify customer support tickets and assign priority levels. The system helps support teams reduce manual ticket sorting, identify urgent issues faster, and improve overall response efficiency.

The project simulates a real-world support operations workflow commonly used in SaaS platforms, IT service desks, and customer support centers.

---

## Business Problem

Organizations receive a large number of customer support requests every day. Manual ticket triaging can lead to:

* Delayed responses to critical issues
* Incorrect ticket categorization
* Increased workload for support agents
* Reduced customer satisfaction

This system automates ticket analysis by predicting both the ticket category and priority level, enabling faster and smarter support operations.

---

## Objectives

* Automatically classify support tickets into predefined categories
* Predict ticket priority levels
* Reduce manual effort in ticket management
* Provide business-oriented SLA recommendations
* Evaluate model performance using standard machine learning metrics

---

## Dataset

**Dataset:** Customer Support Ticket Dataset

The dataset contains customer support records with:

* Ticket Subject
* Ticket Description
* Ticket Type
* Ticket Priority

Additional customer and ticket-related attributes were included in the original dataset but only relevant NLP features were used for classification.

Dataset Size: **8,469 support tickets**

---

## Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

---

## Project Workflow

### 1. Data Preprocessing

Text data was cleaned using:

* Lowercasing
* Punctuation removal
* Stopword removal
* Tokenization

### 2. Feature Engineering

Ticket Subject and Ticket Description were combined and transformed into numerical features using:

* TF-IDF Vectorization
* Unigrams and Bigrams

### 3. Ticket Classification

The system predicts ticket categories such as:

* Billing Inquiry
* Product Inquiry
* Refund Request
* Cancellation Request
* Technical Issue

### 4. Priority Prediction

The system predicts ticket urgency levels:

* Critical
* High
* Medium
* Low

### 5. Business SLA Recommendation

Based on the predicted priority level, the system recommends response urgency:

| Priority | Recommended Action          |
| -------- | --------------------------- |
| Critical | Immediate Response Required |
| High     | Respond Within 4 Hours      |
| Medium   | Respond Within 24 Hours     |
| Low      | Respond Within 48 Hours     |

---

## Machine Learning Models

### Logistic Regression

Used as the primary classification model for:

* Ticket Category Classification
* Ticket Priority Classification

### Multinomial Naive Bayes

Used for comparative evaluation of category prediction performance.

---

## Model Evaluation

Evaluation metrics used:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

### Results

#### Ticket Category Classification

| Model                   | Accuracy |
| ----------------------- | -------- |
| Logistic Regression     | 20.78%   |
| Multinomial Naive Bayes | 20.72%   |

#### Priority Classification

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 24.97%   |

The dataset contains highly balanced and semantically similar ticket classes, making classification a challenging real-world NLP problem.

---

## Visualizations

The project generates:

* Ticket Category Distribution
* Priority Distribution
* Confusion Matrix

These visualizations help analyze class distribution and model performance.

---

## Sample Prediction

### Input Ticket

My payment was deducted but the order failed. I need a refund immediately.

### Output

**Predicted Category:** Product Inquiry

**Predicted Priority:** Critical

**Recommended SLA:** Immediate Response Required

---

## Project Structure

```text
FUTURE_ML_02/
│
├── data/
│   └── customer_support_tickets.csv
│
├── support_ticket_classification.py
│
├── ticket_classifier.pkl
├── priority_classifier.pkl
├── tfidf_vectorizer.pkl
│
├── confusion_matrix.png
├── category_distribution.png
├── priority_distribution.png
│
├── requirements.txt
└── README.md
```

---

## Key Skills Demonstrated

* Natural Language Processing (NLP)
* Text Preprocessing
* TF-IDF Feature Engineering
* Machine Learning Classification
* Model Evaluation
* Data Visualization
* Business Process Automation
* Support Analytics

---

## Future Improvements

* Deploy as a web application using Flask or Streamlit
* Integrate advanced NLP models such as BERT
* Implement automated ticket routing
* Add real-time support dashboard
* Improve classification performance with domain-specific datasets

---

## Conclusion

This project demonstrates how NLP and Machine Learning can be applied to automate support ticket management. By classifying tickets, predicting priorities, and recommending response actions, the system helps organizations improve operational efficiency and customer support performance.
