import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

pdf = PyPDFLoader(r"Documents\python_beginner_guide_10_pages.pdf")
txt = TextLoader(
    "Documents/generative_ai_beginner_guide.txt",
    encoding="utf-8"
)
docs = pdf.load() + txt.load() 

Splitter = RecursiveCharacterTextSplitter(    
        separators=["/n/n","/n"," ",""],
        chunk_size=300,
        chunk_overlap=200  
)
chunks = Splitter.split_documents(docs)
embedding = HuggingFaceEmbeddings(model = ("sentence-transformers/all-MiniLM-L6-v2"))
vector_store = FAISS.from_documents(chunks,embedding)
retriever = vector_store.as_retriever(search_type="mmr",search_kwargs={"k": 3})

llm = ChatGoogleGenerativeAI(model=os.getenv("Gemini_Model_Name"), api_key = os.getenv("Gemini_Api_Key"))

prompt = ChatPromptTemplate.from_template("""
You are a Python and AI programming tutor.
Explain the answer using only the provided context.
Do not assume information that is not available.
If the answer is missing, say "Information not available".
Context: {context}
Question: {question}
Explain in simple English with examples.
Give the answer in 5 bullet points.""")

chain = ( { "context": retriever, "question": RunnablePassthrough()}| prompt | llm | StrOutputParser())

#def chatbot(question:str):
    #response = chain.invoke(question)
    #print( "\nQ : ", question)
    #print( "\nA : ", response)

#request =input(print(" Ask me anything..."))
#chatbot(request)


def chat(question: str):

    response = chain.invoke(question)

    return response

def chatbot(history, question):

    # Your RAG logic here

    response = chain.invoke({
        "question": question
    })

    history.append(("human", question))
    history.append(("ai", response))

    return response
