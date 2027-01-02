
import os
from pathlib import Path
from dotenv import load_dotenv

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from operator import itemgetter


# --------------------------------
# 1. Load environment variables
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


def get_secret(key):
    value = os.getenv(key)

    if not value:
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None

    return value


api_key = get_secret("Gemini_Api_Key")
model_name = get_secret("Gemini_Model_Name")

if not api_key:
    raise ValueError("Gemini API key is missing.")

if not model_name:
    raise ValueError("Gemini model name is missing.")


# --------------------------------
# 2. Load PDF and TXT documents
# --------------------------------

pdf_path = BASE_DIR / "Documents" / "python_beginner_guide_10_pages.pdf"

txt_path = BASE_DIR / "Documents" / "generative_ai_beginner_guide.txt"

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

if not txt_path.exists():
    raise FileNotFoundError(f"TXT file not found: {txt_path}")

pdf_loader = PyPDFLoader(str(pdf_path))

txt_loader = TextLoader(
    str(txt_path),
    encoding="utf-8"
)

docs = pdf_loader.load() + txt_loader.load()


# --------------------------------
# 3. Split documents into chunks
# --------------------------------

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)


# --------------------------------
# 4. Create embeddings
# --------------------------------

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# 5. Create FAISS vector database
# --------------------------------

vector_store = FAISS.from_documents(
    chunks,
    embedding
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)


# --------------------------------
# 6. Configure Gemini LLM
# --------------------------------

llm = ChatGoogleGenerativeAI(
    model=model_name,
    google_api_key=api_key,
    temperature=0.3
)


# --------------------------------
# 7. Create system prompt
# --------------------------------

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a Python and AI programming tutor.

        Answer using ONLY the provided context.
        Do not use outside knowledge.

        If the answer is missing, say:
        "Information not available."

        Explain in simple English.
        Give examples when available.
        Answer in 5 bullet points.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])


# --------------------------------
# 8. Create RAG chain
# --------------------------------

def format_docs(documents):
    return "\n\n".join(
        document.page_content
        for document in documents
    )


chain = (
    {
        "context": itemgetter("question") | retriever | format_docs,
        "question": itemgetter("question"),
        "history": itemgetter("history")
    }
    | prompt
    | llm
    | StrOutputParser()
)


# --------------------------------
# 9. Create chat function
# --------------------------------

def chat(history, question):

    response = chain.invoke({
        "history": history,
        "question": question
    })

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=response))

    return response
