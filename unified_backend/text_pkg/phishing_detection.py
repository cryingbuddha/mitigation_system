import streamlit as st
from transformers import pipeline
import re

# Load DistilBERT model for phishing detection
@st.cache_resource
def load_phishing_model():
    model_id = "mrm8488/distilbert-base-uncased-finetuned-phishing"
    return pipeline("text-classification", model=model_id)

def predict_phishing(classifier, text):
    # DistilBERT usually has a 512 token limit
    results = classifier(text[:512])
    top_result = results[0]
    label = top_result['label']
    score = top_result['score']
    
    # Map model labels to human readable ones
    is_phishing = "phishing" in label.lower() or label == "LABEL_1"
    return "Phishing" if is_phishing else "Safe", score

def main():
    st.set_page_config(page_title="Mitigation System - Phishing Guard", layout="wide")
    st.title("🛡️ AI Phishing Detection (DistilBERT)")
    
    classifier = load_phishing_model()
    
    email_input = st.text_area("Paste the message content here:", height=300)
    
    if st.button("Analyze Content"):
        if email_input:
            with st.spinner("Analyzing with DistilBERT..."):
                result, confidence = predict_phishing(classifier, email_input)
                
                if result == "Phishing":
                    st.error(f"🚨 ALERT: This message is likely PHISHING! (Confidence: {confidence*100:.2f}%)")
                else:
                    st.success(f"✅ Safe: No threat detected. (Confidence: {confidence*100:.2f}%)")
        else:
            st.warning("Please enter some text to analyze.")

if __name__ == '__main__':
    main()
