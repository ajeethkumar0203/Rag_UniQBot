
import streamlit as st

from Rag_Backend import chatbot


# ---------------------------------
# 1. Page configuration
# ---------------------------------

st.set_page_config(
    page_title="UniQ Bot",
    page_icon="🙃",
    layout="centered"
)


# ---------------------------------
# 2. Custom title
# ---------------------------------

st.title(" UniQ Bot")

st.caption("Your AI assistant powered by RAG technology")

#st.divider()


# ---------------------------------
# 3. Initialize chat history
# ---------------------------------

if "history" not in st.session_state:

    st.session_state.history = []


# ---------------------------------
# 4. Display previous messages
# ---------------------------------

for role, message in st.session_state.history:

    if role == "human":

        with st.chat_message("user"):

            st.write(message)

    else:

        with st.chat_message("assistant"):

            st.write(message)


# ---------------------------------
# 5. Get user question
# ---------------------------------

question = st.chat_input("Ask me anything...")


# ---------------------------------
# 6. Process user question
# ---------------------------------

if question:

    # Display user question

    with st.chat_message("user"):

        st.write(question)

    # Generate AI response

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = chatbot(
                    st.session_state.history,
                    question
                )

                st.write(response)

            except Exception as e:

                st.error(f"Error: {e}")
