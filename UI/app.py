import streamlit as st
import requests

st.title("DevOps AI Assistant")

user_input = st.text_input("Ask a question")

if st.button("Ask"):

    res = requests.get(
        "http://127.0.0.1:8000/chat",
        params={"prompt": user_input}
    )

    st.write(res.json()["response"])