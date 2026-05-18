from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import os

PERSIST_DIR = "./chroma_db"
embeddings = OllamaEmbeddings(model="nomic-embed-text")

if os.path.exists(PERSIST_DIR):
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    print(f"Total chunks in DB: {len(db.get()['ids'])}\n")
    retriever = db.as_retriever(search_kwargs={"k": 5})
    
    query = "What is the leave policy?" # Change this to test different queries
    docs = retriever.invoke(query)
    
    print(f"Query: {query}\n")
    print(f"Found {len(docs)} documents.\n")
    for i, doc in enumerate(docs):
        print(f"--- Document {i+1} ---")
        print(f"Content: {doc.page_content[:500]}...")
        print(f"Metadata: {doc.metadata}\n")
else:
    print("DB not found.")
