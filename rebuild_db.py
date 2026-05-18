import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

PERSIST_DIR = "./chroma_db"
PDF_PATH = "hr_policy.pdf"

print("Deleting old vector DB...")
if os.path.exists(PERSIST_DIR):
    shutil.rmtree(PERSIST_DIR)

print("Loading PDF...")
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print("Splitting text with new overlap...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500, 
    chunk_overlap=300
)
texts = text_splitter.split_documents(documents)

print(f"Creating new DB with {len(texts)} chunks...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma.from_documents(
    texts, 
    embedding=embeddings, 
    persist_directory=PERSIST_DIR
)

print("Done! Vector DB has been refreshed with new settings.")
