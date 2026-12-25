import os
from typing import TypedDict,Annotated
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()


embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_retriever(pdf_path:str):
    loader=PyPDFLoader(pdf_path)
    document=loader.load()

    splitter=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=100)

    chunks=splitter.split_documents(document)

    vectorstore=FAISS.from_documents(chunks)

    return vectorstore.as_retriever(search_kwargs={"k":4})

acedemic_retriever=build_retriever("academcis_handbook.pdf")
fee_retriever=build_retriever("fee_stucture.pdf")


llm=ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.4
)

class State(TypedDict):
    program: str
    messages :Annotated[list,add_messages]
    query_type: str
    retrieved_context: str





    

