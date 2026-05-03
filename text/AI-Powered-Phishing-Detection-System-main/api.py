import os
import re
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from nltk.corpus import stopwords
import nltk

# Download NLTK data
nltk.download('stopwords')
STOPWORDS = set(stopwords.words("english"))

app = Flask(__name__)
CORS(app)

# Load the model
MODEL_PATH = 'phishing_model.pkl'
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
else:
    print("Model file not found!")
    model = None

def clean_email_body(email_body):
    # Removing non-alphabetic characters
    email_body = re.sub(r'[^a-zA-Z\s]', '', email_body)
    # Lowercasing and removing stopwords
    email_body = ' '.join([word.lower() for word in email_body.split() if word.lower() not in STOPWORDS])
    return email_body

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400

    email_body = data['text']
    cleaned_body = clean_email_body(email_body)
    
    # Predict using the trained model
    # The model is a pipeline: CountVectorizer -> MultinomialNB
    prediction = model.predict([cleaned_body])[0]
    
    # Get probabilities
    probabilities = model.predict_proba([cleaned_body])[0]
    # Assuming label 1 is Phishing
    phishing_prob = float(probabilities[1])
    
    label = 'Phishing' if prediction == 1 else 'Safe'
    
    return jsonify({
        "label": label,
        "risk_score": round(phishing_prob * 100, 2),
        "prediction": int(prediction)
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
