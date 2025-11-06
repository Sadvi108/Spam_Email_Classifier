# src/predict.py
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "saved_models" / "best_model.joblib"

model = joblib.load(MODEL_PATH)

def predict_message(text: str):
    pred = model.predict([text])[0]
    label = "SPAM" if pred == 1 else "HAM"
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba([text])[0][1]
    print("Message:", text)
    print("Prediction:", label)
    if prob is not None:
        print(f"Spam Probability: {prob:.2f}")

if __name__ == "__main__":
    test_msg = input("Enter a message to classify: ")
    predict_message(test_msg)
