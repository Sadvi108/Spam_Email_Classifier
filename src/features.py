import re
from sklearn.base import BaseEstimator, TransformerMixin

class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        cleaned = []
        for text in X:
            # Convert to lowercase
            text = text.lower()
            # Remove punctuation and numbers
            text = re.sub(r'[^\w\s]', '', text)
            text = re.sub(r'\d+', '', text)
            # Remove extra whitespaces
            text = re.sub(r'\s+', ' ', text).strip()
            cleaned.append(text)
        return cleaned
