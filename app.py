from flask import Flask, request, jsonify
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from flask_cors import CORS
import os
import logging
import time

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- Flask Setup ----------
app = Flask(__name__)
CORS(app)

# ---------- Constants ----------
PERSIST_DIR = "./chroma_db"
PDF_PATH = "hr_policy.pdf"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# ---------- Vector DB (load once at startup) ----------
embeddings = OllamaEmbeddings(model="nomic-embed-text")

if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
    logger.info("Loading existing vector DB from %s...", PERSIST_DIR)
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
else:
    if not os.path.exists(PDF_PATH):
        logger.error("PDF file not found at %s. Please ensure the file exists.", PDF_PATH)
        raise FileNotFoundError(f"Could not find {PDF_PATH}")
    
    logger.info("Building vector DB from PDF: %s...", PDF_PATH)
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    db = Chroma.from_documents(
        texts, embedding=embeddings, persist_directory=PERSIST_DIR
    )
    logger.info("Vector DB built successfully with %d chunks.", len(texts))

# ---------- LLM (Groq — cloud, fast inference) ----------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=60, # Reduced to strictly limit API usage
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

logger.info("Flask server ready!")

# ---------- Global Chat History ----------
# We store a simple global list of (role, message) tuples.
global_chat_history = []


# ---------- Routes ----------
@app.route("/chat", methods=["POST"])
def chat():
    global global_chat_history
    data = request.get_json(silent=True)
    if not data or "question" not in data:
        return jsonify({"error": "Please provide a question"}), 400

    question = data["question"].strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    try:
        start = time.perf_counter()
        if len(global_chat_history) == 0:
            # First question of session: use optimized single-LLM chain (extremely fast)
            result = qa_chain_single.invoke({"input": question})
        else:
            # Follow-up question: use history-aware chain
            result = qa_chain.invoke({
                "input": question,
                "chat_history": global_chat_history
            })
        answer = result["answer"]
        elapsed = time.perf_counter() - start
        logger.info("Answered in %.2fs: %s", elapsed, question)

        # Update chat history
        global_chat_history.append(("human", question))
        global_chat_history.append(("ai", answer))
        
        # Keep only the last 10 messages (5 interactions) to prevent prompt overflow
        if len(global_chat_history) > 10:
            global_chat_history = global_chat_history[-10:]

        return jsonify({"answer": answer})

    except Exception as e:
        logger.exception("Error processing question")
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/clear", methods=["POST"])
def clear_history():
    global global_chat_history
    global_chat_history = []
    logger.info("Chat history cleared.")
    return jsonify({"status": "success", "message": "Chat history cleared"})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=False, port=7860, host="0.0.0.0", threaded=True)