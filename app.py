import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Page Title
st.title("🕵️ Fake Product Review Spotter")
st.write("Paste any product review below to check if it's Real or Fake.")


# 2. Load data and train the model (cached so it runs fast)
@st.cache_resource
def train_model():
    # Read the CSV file
    df = pd.read_csv("reviews.csv")

    # Keep only the review text and label, drop empty rows
    df = df[["text_", "label"]].dropna()

    # Convert text into numbers so the computer can understand it
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(df["text_"])
    y = df["label"]  # 'CG' = Fake, 'OR' = Real

    # Train a simple, fast ML model
    model = LogisticRegression()
    model.fit(X, y)

    return vectorizer, model


vectorizer, model = train_model()

# 3. Create the text box for the user
user_review = st.text_area("Enter Review Here:", height=150)

# 4. Predict when the button is clicked
if st.button("Check Review"):
    if user_review.strip() == "":
        st.warning("Please type or paste a review first!")
    else:
        # Turn the user's review into numbers and predict
        review_numbers = vectorizer.transform([user_review])
        prediction = model.predict(review_numbers)[0]
        confidence = model.predict_proba(review_numbers).max() * 100

        # Show the result
        if prediction == "CG":
            st.error(
                f"🚨 **FAKE REVIEW DETECTED** (Confidence: {confidence:.1f}%)"
            )
        else:
            st.success(f"✅ **REAL REVIEW** (Confidence: {confidence:.1f}%)")
         # python -m streamlit run app.py   