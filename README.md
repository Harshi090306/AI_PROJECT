# AI Chatbot using RAG (Retrieval-Augmented Generation)

An elegant, beginner-friendly offline AI chatbot powered by semantic search. This application leverages Python, Gradio, Sentence Transformers, and ChromaDB to demonstrate core Retrieval-Augmented Generation (RAG) principles.

---

## 🚀 Key Features

* **Prepopulated Semantic Knowledge Base**: Instant answers to coding and AI-related questions (OOPs, recursion, Python basics, etc.).
* **Dynamic PDF & TXT Ingestion**: Drag-and-drop custom documents to parse, chunk, embed, and index them in real-time.
* **Hybrid Search Flow**: Query preset questions, custom documents, or search both simultaneously.
* **Typing Animation & Telemetry**: Visual streaming responses, similarity confidence percentages, and citation tracking.
* **Premium Theme Layout**: Cyber-dark glassmorphism theme styled with glowing neon purple and cyan colors.
* **100% Local & Free**: Runs fully locally with no external API keys (Gemini/OpenAI) required.

---

## 🧬 Architecture

```
                  ┌───────────────────┐
                  │   User Question   │
                  └─────────┬─────────┘
                            │
                            ▼
              ┌───────────────────────────┐
              │   Sentence Transformers   │
              │    (all-MiniLM-L6-v2)     │
              └─────────────┬─────────────┘
                            │ (384-Dim Vector Embedding)
                            ▼
              ┌───────────────────────────┐
              │    ChromaDB Vector DB     │
              │  (Preset / Custom Docs)   │
              └─────────────┬─────────────┘
                            │ (Cosine Distance Search)
                            ▼
              ┌───────────────────────────┐
              │  Retrieve Best Matches    │
              └─────────────┬─────────────┘
                            │
                            ▼
              ┌───────────────────────────┐
              │   Gradio Chat Terminal    │
              └───────────────────────────┘
```

---

## 🛠️ Installation & Setup

Ensure you have **Python 3.9+** installed on your system.

### 1. Clone or Copy Project Files
Place `app.py` and `requirements.txt` in a project directory of your choice.

### 2. Install Dependencies
Run the following command in your terminal to install the necessary libraries:
```bash
pip install -r requirements.txt
```

### 3. Launch the Application
Run the main script:
```bash
python app.py
```

### 4. Access the Chatbot
Open your web browser and navigate to:
* **Local URL**: `http://localhost:7860`

---

## 📁 Repository Structure

```
├── app.py                  # Full RAG backend and Gradio interface in one file
├── requirements.txt        # Python dependency list
├── README.md               # User manual and RAG explanation
└── chroma_db/              # Persistent SQLite ChromaDB database storage (auto-generated)
```

---

## 🚀 Deploying to Hugging Face Spaces

This project is fully structured to run out of the box on Hugging Face Spaces!

### Steps to Deploy:
1. Create a free account on [Hugging Face](https://huggingface.co/).
2. Click on **New** -> **Space** in the top navigation.
3. Name your Space (e.g., `ai-rag-chatbot`).
4. Select **Gradio** as the SDK.
5. Set the Space type to **Public** (or Private).
6. Create the Space.
7. Clone the Space's Git repository or upload the files directly via the browser interface:
   * **`app.py`**
   * **`requirements.txt`**
8. Hugging Face Spaces will automatically install the packages from `requirements.txt` and launch `app.py` on its secure hosting servers!

---

## 🧠 Educational Concepts for Beginners

### 1. What is a Vector Embedding?
Instead of matching keywords (which fails if different words are used to mean the same thing, like "OOPs" vs "Object-Oriented Programming"), we convert sentences into list of floats (called embeddings) using **Sentence Transformers**. These numbers represent the *semantic meaning* of the text in high-dimensional space.

### 2. Why ChromaDB?
ChromaDB is a **vector database**. It specializes in storing these high-dimensional embeddings and measuring the distance between them. When you ask a question, it computes the **Cosine Distance** between your question's vector and all vectors in the database, returning the closest ones.

### 3. What is RAG?
**Retrieval-Augmented Generation** fetches external files or documents to answer queries. In standard generative RAG, these retrieved documents are passed to an LLM (like GPT-4 or Gemini) to write a summary. In this lightweight demonstration, the chatbot retrieves the *exact* matching knowledge card directly, showcasing the crucial "Retrieval" aspect of RAG!
