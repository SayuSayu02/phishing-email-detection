import streamlit as st
import joblib
import shap
import re
import numpy as np
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load model and vectorizer
rf = joblib.load("rf_model.pkl")
tfidf = joblib.load("vectorizer.pkl")



# SHAP explainer
explainer = shap.TreeExplainer(rf)

# Preprocessing setup
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Clean text function
def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

# UI
st.title("Phishing Email Detection using XAI")
st.markdown("---")

st.subheader("Model Performance")

#  Best Model Badge
st.markdown("""
<span style='background-color:#28a745; color:white; padding:8px 16px; 
border-radius:12px; font-size:18px; font-weight:bold;'>
Best Model: Random Forest
</span>
""", unsafe_allow_html=True)

st.write("")  # spacing

col1, col2 = st.columns(2)

with col1:
    st.metric(" Random Forest", "0.983", "Best ")

with col2:
    st.metric(" Decision Tree", "0.955")


st.subheader("Enter Email")

email = st.text_area("Paste email content here...", height=150)
# email = st.text_area("Enter Email Text")

if st.button("Check Email"):

    # Step 1: Clean text
    cleaned = clean_text(email)

    # Step 2: TF-IDF
    text_vec = tfidf.transform([cleaned]).toarray()

    # Step 3: Structural features
    has_url = 1 if re.search(r'http\S+|www\S+', email) else 0
    email_length = len(email)
    special_char_count = len(re.findall(r'[!$#@]', email))

    # Step 4: Combine features
    feature_names = list(tfidf.get_feature_names_out()) + [
        "has_url", "email_length", "special_char_count"
    ]

    final_input = np.concatenate([
        text_vec,
        [[has_url, email_length, special_char_count]]
    ], axis=1)

    #  Convert to DataFrame 
    final_input_df = pd.DataFrame(final_input, columns=feature_names)

    #  Prediction 
    pred = rf.predict(final_input_df)[0]
    prob = rf.predict_proba(final_input_df)[0][1]


    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Prediction")
        if pred == 1:
            st.error("Phishing Email")
        else:
            st.success("Legitimate Email")

    with col2:
        st.subheader("Confidence")
        st.info(f"{round(prob, 3)}")    

    
    
    #shap
    
    shap_values = explainer.shap_values(final_input_df, check_additivity=False)
    if isinstance(shap_values, list):
     shap_vals = shap_values[1][0]
    else:
     shap_vals = shap_values[0]
     
    shap_vals = np.array(shap_vals).flatten()
    # Get  features
    text_features = tfidf.get_feature_names_out()
    text_values = text_vec.flatten()

    nonzero_indices = np.where(text_values > 0)[0]
    
    # Select SHAP values only for those
    filtered_indices = nonzero_indices[
     np.argsort(np.abs(shap_vals[nonzero_indices]))[-5:]
    ]
    
    st.markdown("---")
    st.subheader(" Reason :")
    
    for i in filtered_indices[::-1]:
     st.write(f"• {text_features[i]}")

    
    












