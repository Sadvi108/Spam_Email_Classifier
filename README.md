# Spam Email Classifier

A machine learning project for classifying SMS messages as spam or ham (non-spam) using natural language processing and supervised learning algorithms.

## Overview

This project implements a spam email classifier trained on the SMS Spam Collection dataset. It uses text preprocessing, TF-IDF vectorization, and multiple machine learning models to achieve high accuracy in detecting spam messages.

## Features

- **Data Preparation**: Script to load and clean the dataset.
- **Text Preprocessing**: Custom text cleaner to normalize and clean SMS text.
- **Model Training**: Trains and compares multiple models (Naive Bayes, Logistic Regression, LinearSVC).
- **Model Evaluation**: Generates classification reports and confusion matrices.
- **Prediction**: Command-line interface for classifying new messages.
- **Model Persistence**: Saves the best-performing model for later use.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Sadvi108/Spam_Email_Classifier.git
   cd Spam_Email_Classifier
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Prepare the Data**:
   ```bash
   python src/download_and_prepare.py
   ```

2. **Train the Model**:
   ```bash
   python src/train.py
   ```

3. **Evaluate the Model**:
   ```bash
   python src/evaluate.py
   ```

4. **Predict on New Messages**:
   ```bash
   python src/predict.py
   ```
   Enter a message when prompted.

## Dataset

The project uses the SMS Spam Collection dataset, which contains labeled SMS messages categorized as 'ham' or 'spam'. The dataset is included in the `data/` directory as `sms_spam.csv`.

## Models

The following models are trained and compared:
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier (LinearSVC)

The best model (based on F1-score) is saved to `saved_models/best_model.joblib`.

## Project Structure

```
Spam_Email_Classifier/
├── data/
│   ├── sms_spam.csv          # Dataset
│   └── spam.csv               # Additional data file
├── saved_models/
│   └── best_model.joblib      # Trained model
├── src/
│   ├── __init__.py
│   ├── download_and_prepare.py  # Data loading and cleaning
│   ├── features.py             # Text preprocessing
│   ├── train.py                # Model training
│   ├── evaluate.py             # Model evaluation
│   └── predict.py              # Prediction script
├── .gitignore
├── requirements.txt
└── README.md
```

## Dependencies

- Python 3.7+
- scikit-learn
- pandas
- numpy
- joblib
- matplotlib
- nltk (for potential future enhancements)

See `requirements.txt` for full list.

## Contributing

Feel free to fork the repository and submit pull requests for improvements or bug fixes.

## License

This project is open-source. Please check the license file if available.
