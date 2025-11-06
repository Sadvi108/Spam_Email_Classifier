# src/train.py
import os
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.features import TextCleaner
DATA_PATH = ROOT / "data" / "sms_spam.csv"
SAVE_DIR = ROOT / "saved_models"
SAVE_DIR.mkdir(exist_ok=True)

print(f"📂 Loading dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
X = df['message'].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

vectorizer = Pipeline([
    ('clean', TextCleaner()),
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000))
])

models = {
    'NaiveBayes': MultinomialNB(),
    'LogisticRegression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'LinearSVC': LinearSVC(class_weight='balanced', max_iter=3000)
}

best_model = None
best_score = -1
best_name = ""

for name, model in models.items():
    print(f"\n🔹 Training {name} ...")
    pipe = Pipeline([('vect', vectorizer), ('clf', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    f1 = f1_score(y_test, preds)
    print(f"F1 Score: {f1:.4f}")
    print(classification_report(y_test, preds, digits=4))
    if f1 > best_score:
        best_score = f1
        best_model = pipe
        best_name = name

print(f"\n🏆 Best Model: {best_name} (F1 = {best_score:.4f})")
joblib.dump(best_model, SAVE_DIR / "best_model.joblib")
print("💾 Model saved to:", SAVE_DIR / "best_model.joblib")
