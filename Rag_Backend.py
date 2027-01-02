
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

pdf_path = BASE_DIR / "Documents" / "python_beginner_guide_10_pages.pdf"
txt_path = BASE_DIR / "Documents" / "generative_ai_beginner_guide.txt"

pdf_loader = PyPDFLoader(str(pdf_path))
txt_loader = TextLoader(str(txt_path), encoding="utf-8")

docs = pdf_loader.load() + txt_loader.load()

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=300,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(
    chunks,
    embedding
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("Gemini_Model_Name"),
    google_api_key=os.getenv("Gemini_Api_Key"),
    temperature=0.3
)

prompt = ChatPromptTemplate.from_template(
    """
    You are a Python and AI programming tutor.
    Answer the question using only the provided context.
    Do not assume information that is not available.
    If the answer is missing, say:
    "Ask Me about AI and Python..."
    Context:
    {context}
    Question:
    {question}
    Explain in simple English with examples.
    Give the answer in 5 bullet points.
    """
)


chain = ( {"context": retriever,"question": RunnablePassthrough()}| prompt| llm | StrOutputParser())


def chatbot(history, question: str):
    user_question = question.lower().strip()
    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    thanks = [
        "thank you",
        "thanks",
        "thank u"
    ]

    goodbye = [
        "bye",
        "goodbye",
        "see you"
    ]

    if user_question in greetings:
        response = "Hello!  Welcome to UniQ Bot. How can I help you today?"

    elif user_question in thanks:
        response = "You're welcome!  Feel free to ask me anything."

    elif user_question in goodbye:
        response = "Goodbye! Have a great day."

    else:
        response = chain.invoke(question)

    history.append(("human", question))
    history.append(("ai", response))

    return response
