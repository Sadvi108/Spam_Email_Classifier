# src/evaluate.py
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "saved_models" / "best_model.joblib"
DATA_PATH = ROOT / "data" / "sms_spam.csv"

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

from sklearn.model_selection import train_test_split
_, X_test, _, y_test = train_test_split(df['message'], df['label'], test_size=0.2, stratify=df['label'], random_state=42)

preds = model.predict(X_test)
print("Classification Report:\n")
print(classification_report(y_test, preds, digits=4))

cm = confusion_matrix(y_test, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
disp.plot()
plt.show()
