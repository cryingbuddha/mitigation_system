import os
import subprocess
import sys

def run_command(command):
    print(f"Running: {command}")
    try:
        subprocess.check_call(command, shell=True)
    except Exception as e:
        print(f"Command failed (might be expected): {e}")

def setup():
    print("=== Mitigation System Demo Setup ===")
    
    # 1. Install Requirements (Local ones only)
    print("\n1. Installing Python dependencies...")
    # Using a subset that doesn't include the heavy torch/transformers if not needed
    # but we'll stick to the requirements.txt and just skip the manual downloads.
    run_command("pip install fastapi uvicorn pydantic python-multipart joblib pandas scikit-learn pillow")
    
    # 2. Download NLTK data
    print("\n2. Downloading NLTK stopwords...")
    try:
        import nltk
        nltk.download('stopwords')
        nltk.download('punkt')
    except:
        print("NLTK download failed, continuing...")
    
    # 3. Ensure Phishing model exists
    print("\n3. Verifying local models...")
    if not os.path.exists('text/phishing_model.pkl'):
        print("Training local phishing model (Random Forest)...")
        # Run a small training script to create the pkl
        train_script = """
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
import joblib

# Create a small dummy dataset if emails.csv is missing
data = pd.DataFrame({
    'email_body': ['Your password was changed', 'Click here for prize', 'Hello team', 'Urgent bank verify'],
    'label': [0, 1, 0, 1]
})
if os.path.exists('text/emails.csv'):
    data = pd.read_csv('text/emails.csv')

X = data['email_body']
y = data['label']
model = make_pipeline(TfidfVectorizer(), RandomForestClassifier())
model.fit(X, y)
joblib.dump(model, 'text/phishing_model.pkl')
"""
        with open('temp_train.py', 'w') as f: f.write(train_script)
        run_command("python temp_train.py")
        if os.path.exists('temp_train.py'): os.remove('temp_train.py')

    print("\n=== Setup Complete (Demo Mode) ===")
    print("The system is now optimized for offline/stable demonstration.")
    print("Backend: python unified_backend/main.py")
    print("Frontend: cd unified_frontend && npm run dev")

if __name__ == "__main__":
    setup()
