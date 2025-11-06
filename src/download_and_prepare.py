# src/download_and_prepare.py
import os
import pandas as pd

# Path to your existing dataset
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)
DATA_PATH = os.path.join(DATA_DIR, 'sms_spam.csv')  # your downloaded file here

# 1. Load dataset
df = pd.read_csv(DATA_PATH, encoding='latin-1')
print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# 2. Clean up column names (Kaggle version has extra unnamed columns)
if 'v1' in df.columns and 'v2' in df.columns:
    df = df.rename(columns={'v1': 'label', 'v2': 'message'})
    df = df[['label', 'message']]

# 3. Remove rows with missing values
df = df.dropna()

# 4. Save cleaned file (overwrite the same one)
df.to_csv(DATA_PATH, index=False)
print(f"✅ Cleaned dataset saved to: {DATA_PATH}")
print("Preview after cleaning:")
print(df.head())
