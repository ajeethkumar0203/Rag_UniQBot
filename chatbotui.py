import streamlit as st
from Rag_pdf_chatbot import chatbot


st.title("UniQ Bot ")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    role = "user" if msg.type == "human" else "assistant"
    st.chat_message(role).write(msg.content)

question = st.chat_input("Ask me anything about AI and Python....")

if question:
    st.chat_message("user").write(question)

    st.chat_message("assistant").write(
        chatbot(st.session_state.history, question)
    )