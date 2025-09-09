import streamlit as st
import pickle

# Load trained model
model = pickle.load(open("sentiment_model.pkl", "rb"))

st.title("🛍️ Product Review Sentiment Analyzer")
st.write("Enter a product review and check if it’s Positive or Negative.")

review = st.text_area("Enter your review here:")

if st.button("Analyze"):
    prediction = model.predict([review])[0]
    if prediction == "positive":
        st.success("✅ Positive Review")
    else:
        st.error("❌ Negative Review")

