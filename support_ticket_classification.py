import pandas as pd
import re
import nltk
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# DOWNLOAD REQUIRED NLTK DATA
# ==========================================

nltk.download('stopwords')

# ==========================================
# PROJECT HEADER
# ==========================================

print("=" * 70)
print("SUPPORT TICKET CLASSIFICATION & PRIORITIZATION SYSTEM")
print("=" * 70)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/customer_support_tickets.csv")

print("\nOriginal Dataset Shape:", df.shape)

# Keep only required columns

df = df[
    [
        "Ticket Subject",
        "Ticket Description",
        "Ticket Type",
        "Ticket Priority"
    ]
]

df.dropna(inplace=True)

print("Dataset Shape After Cleaning:", df.shape)

# ==========================================
# CLASS DISTRIBUTION
# ==========================================

print("\nTicket Type Distribution:")
print(df["Ticket Type"].value_counts())

print("\nPriority Distribution:")
print(df["Ticket Priority"].value_counts())

# ==========================================
# COMBINE SUBJECT + DESCRIPTION
# ==========================================

df["combined_text"] = (
    df["Ticket Subject"].astype(str)
    + " "
    + df["Ticket Description"].astype(str)
)

# ==========================================
# TEXT CLEANING
# ==========================================

stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

print("\nCleaning Text Data...")

df["clean_text"] = df["combined_text"].apply(clean_text)

print("Text Cleaning Completed")

# ==========================================
# TF-IDF FEATURE EXTRACTION
# ==========================================

print("\nCreating TF-IDF Features...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)

X = vectorizer.fit_transform(
    df["clean_text"]
)

print("TF-IDF Features Created")

# ==========================================
# CATEGORY CLASSIFICATION
# ==========================================

print("\n" + "=" * 70)
print("TICKET CATEGORY CLASSIFICATION")
print("=" * 70)

y_category = df["Ticket Type"]

X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X,
    y_category,
    test_size=0.2,
    random_state=42,
    stratify=y_category
)

# Logistic Regression

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(
    X_train_cat,
    y_train_cat
)

lr_pred = lr_model.predict(
    X_test_cat
)

lr_accuracy = accuracy_score(
    y_test_cat,
    lr_pred
)

print(
    f"\nLogistic Regression Accuracy: {lr_accuracy * 100:.2f}%"
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test_cat,
        lr_pred
    )
)

# Naive Bayes

nb_model = MultinomialNB()

nb_model.fit(
    X_train_cat,
    y_train_cat
)

nb_pred = nb_model.predict(
    X_test_cat
)

nb_accuracy = accuracy_score(
    y_test_cat,
    nb_pred
)

print(
    f"\nNaive Bayes Accuracy: {nb_accuracy * 100:.2f}%"
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test_cat,
    lr_pred
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Ticket Category Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.close()

print("\nConfusion Matrix Saved")

# ==========================================
# PRIORITY CLASSIFICATION
# ==========================================

print("\n" + "=" * 70)
print("PRIORITY CLASSIFICATION")
print("=" * 70)

y_priority = df["Ticket Priority"]

X_train_pri, X_test_pri, y_train_pri, y_test_pri = train_test_split(
    X,
    y_priority,
    test_size=0.2,
    random_state=42,
    stratify=y_priority
)

priority_model = LogisticRegression(
    max_iter=1000
)

priority_model.fit(
    X_train_pri,
    y_train_pri
)

priority_pred = priority_model.predict(
    X_test_pri
)

priority_accuracy = accuracy_score(
    y_test_pri,
    priority_pred
)

print(
    f"\nPriority Classification Accuracy: {priority_accuracy * 100:.2f}%"
)

print("\nPriority Classification Report:\n")

print(
    classification_report(
        y_test_pri,
        priority_pred
    )
)

# ==========================================
# CATEGORY DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

df["Ticket Type"].value_counts().plot(
    kind="bar"
)

plt.title("Ticket Category Distribution")
plt.xlabel("Category")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("category_distribution.png")

plt.close()

print("Category Distribution Graph Saved")

# ==========================================
# PRIORITY DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(6, 6))

df["Ticket Priority"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.ylabel("")
plt.title("Priority Distribution")

plt.tight_layout()

plt.savefig("priority_distribution.png")

plt.close()

print("Priority Distribution Graph Saved")

# ==========================================
# SAVE MODELS
# ==========================================

joblib.dump(
    lr_model,
    "ticket_classifier.pkl"
)

joblib.dump(
    priority_model,
    "priority_classifier.pkl"
)

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)

print("\nModels Saved Successfully")

# ==========================================
# BUSINESS PRIORITY LOGIC (SLA)
# ==========================================

priority_rules = {
    "Critical": "Immediate Response Required",
    "High": "Respond Within 4 Hours",
    "Medium": "Respond Within 24 Hours",
    "Low": "Respond Within 48 Hours"
}

# ==========================================
# SAMPLE PREDICTION
# ==========================================

print("\n" + "=" * 70)
print("SAMPLE PREDICTION")
print("=" * 70)

sample_ticket = """
My payment was deducted but the order failed.
I need a refund immediately.
"""

sample_clean = clean_text(
    sample_ticket
)

sample_vector = vectorizer.transform(
    [sample_clean]
)

predicted_category = lr_model.predict(
    sample_vector
)[0]

predicted_priority = priority_model.predict(
    sample_vector
)[0]

print("\nTicket:")
print(sample_ticket)

print("\nPredicted Category:")
print(predicted_category)

print("\nPredicted Priority:")
print(predicted_priority)

print("\nRecommended SLA:")

if predicted_priority in priority_rules:
    print(priority_rules[predicted_priority])
else:
    print("No SLA Available")

print("\nProject Completed Successfully")
