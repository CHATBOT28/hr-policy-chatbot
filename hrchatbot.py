try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    from langchain_groq import ChatGroq
    from langchain_ollama import OllamaEmbeddings
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
except ImportError:
    # Fallback for older versions or missing standalone packages
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import Chroma
    from langchain_groq import ChatGroq
    from langchain_community.embeddings import OllamaEmbeddings
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
import os
import time

PERSIST_DIR = "./chroma_db"
PDF_PATH = "hr_policy.pdf"

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Only load & split the PDF when we need to build the DB
if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
    print("Loading existing vector DB (skipping PDF & embedding)...")
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
else:
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}")
        exit(1)
        
    print(f"Loading PDF: {PDF_PATH}...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    texts = text_splitter.split_documents(documents)

    print(f"Embedding {len(texts)} chunks... (one-time, may take a few minutes)")
    db = Chroma.from_documents(
        texts,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print("Done! DB saved to disk.")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=60,
)

# ---------- Chain & Memory Setup ----------
retriever = db.as_retriever(search_kwargs={"k": 5})

# 1. History-Aware Retriever Prompt
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

# 2. QA Prompt
qa_system_prompt = """\
You are a professional HR Assistant for IIMA. You must strictly follow these guardrails:

### GUARDRAILS:
1. **Context Only**: Answer the question using ONLY the provided HR policy context. Do not use any external knowledge.
2. **Domain Restriction**: If the question is NOT related to HR policies, leave, attendance, or benefits, politely state that you can only answer questions about the HR policy manual.
3. **Handle Broad/Missing Info**: If the user asks a general question (like "what is the HR policy?"), provide a helpful summary of the retrieved context. If a specific detail is asked and it's not in the context, say: "This specific information is not covered in the current HR policy manual."
4. **Professional Tone**: Always maintain a helpful, professional, and neutral tone.
5. **No Legal Advice**: Do not provide legal or financial advice. Only report what is written in the policy.
6. **Concise Answers**: Keep your answers extremely brief and direct. Maximum 2-3 sentences. Do not over-explain or add unnecessary conversational filler.

### Context:
{context}"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
qa_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# Optimized chain for first/isolated questions (saves 1 full LLM call, runs twice as fast)
qa_prompt_single = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    ("human", "{input}"),
])
question_answer_chain_single = create_stuff_documents_chain(llm, qa_prompt_single)
qa_chain_single = create_retrieval_chain(retriever, question_answer_chain_single)

print("\nReady! Type 'exit' to quit.\n")

chat_history = []

while True:
    query = input("Ask a question: ").strip()
    if not query:
        continue
    if query.lower() == "exit":
        break

    try:
        start = time.perf_counter()
        print("Thinking...")
        if len(chat_history) == 0:
            # First question of session: use optimized single-LLM chain (extremely fast)
            result = qa_chain_single.invoke({"input": query})
        else:
            # Follow-up question: use history-aware chain
            result = qa_chain.invoke({
                "input": query,
                "chat_history": chat_history
            })
        answer = result["answer"]
        elapsed = time.perf_counter() - start
        
        chat_history.append(("human", query))
        chat_history.append(("ai", answer))
        
        print(f"Answer ({elapsed:.1f}s): {answer}")
    except Exception as e:
        print(f"\nError: Could not get an answer.\nDetails: {e}")
    print()