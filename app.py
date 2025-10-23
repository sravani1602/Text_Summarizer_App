import streamlit as st
from transformers import pipeline

# Page setup
st.set_page_config(page_title="AI Text Summarizer", page_icon="🧠", layout="centered")

st.title("🧠 AI Text Summarizer")
st.write("Enter any paragraph and get a concise AI-generated summary below:")

@st.cache_resource
def load_model():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_model()

# User input
user_input = st.text_area("✍️ Enter your text here:", height=250, placeholder="Paste your paragraph here...")

# Generate summary
if st.button("✨ Generate Summary"):
    if user_input.strip():
        with st.spinner("Summarizing... please wait ⏳"):
            summary = summarizer(user_input, max_length=150, min_length=40, do_sample=False)
            st.subheader("📝 Summary:")
            st.success(summary[0]['summary_text'])
    else:
        st.warning("⚠️ Please enter some text first.")

st.markdown("---")
st.caption("🚀 Built with Streamlit and Hugging Face Transformers")
