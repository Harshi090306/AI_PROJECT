"""
AI Chatbot using RAG (Retrieval-Augmented Generation)
===================================================
A beginner-friendly, deployment-ready interactive chatbot built with Python,
Gradio, Sentence Transformers, and ChromaDB.

This app implements a complete offline RAG workflow:
1. Prepopulates a vector database (ChromaDB) with AI and coding questions.
2. Accepts user queries and converts them to embeddings (using all-MiniLM-L6-v2).
3. Performs semantic similarity search on the database.
4. Dynamically processes and indexes uploaded PDF/TXT files.
5. Formats and displays responsive answers with confidence metrics.
"""

import os
import time
import uuid
import gradio as gr
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# ==========================================
# 1. DATABASE MANAGEMENT SECTION (ChromaDB)
# ==========================================

class VectorDBManager:
    """Manages embeddings generation and ChromaDB vector search operations."""
    
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        
        # Load Sentence Transformers embedding model (384-dimensional vector space)
        print("[System] Loading Sentence Transformer model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[System] Model loaded successfully!")
        
        # Initialize ChromaDB persistent storage client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        # Create or fetch collection for predefined QA pairs
        # HNWS space 'cosine' represents 1 - cosine_similarity
        self.preset_collection = self.client.get_or_create_collection(
            name="rag_preset_qa",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Create or fetch collection for uploaded PDF/TXT dynamic document chunks
        self.document_collection = self.client.get_or_create_collection(
            name="rag_uploaded_docs",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Prepopulate the database with sample AI/Coding questions
        self._prepopulate_presets()

    def _prepopulate_presets(self):
        """Populates the vector store with initial coding and AI questions if empty."""
        if self.preset_collection.count() == 0:
            print("[System] Predefined QA collection is empty. Populating dataset...")
            
            presets = [
                {
                    "question": "What is Python?",
                    "answer": "Python is a high-level, interpreted, general-purpose programming language. It is known for its simple, readable syntax and versatility, making it perfect for beginners and experts alike. Python is widely used in web development, data science, artificial intelligence, automation, and general software engineering."
                },
                {
                    "question": "Explain inheritance in OOPs.",
                    "answer": "Inheritance is a fundamental pillar of Object-Oriented Programming (OOP). It allows a new class (child or derived class) to inherit attributes and methods from an existing class (parent or base class). This promotes code reusability, simplifies maintenance, and enables hierarchical class relationships."
                },
                {
                    "question": "What is machine learning?",
                    "answer": "Machine Learning (ML) is a subset of Artificial Intelligence (AI) that enables systems to learn from data, identify patterns, and make predictions or decisions without being explicitly programmed. ML algorithms train on historical data to generalize to new, unseen inputs. Main types include Supervised, Unsupervised, and Reinforcement learning."
                },
                {
                    "question": "What is the difference between a list and a tuple in Python?",
                    "answer": "The primary differences between lists and tuples in Python are:\n\n1. **Mutability**: Lists are mutable (can be altered after creation), whereas tuples are immutable (cannot be changed).\n2. **Syntax**: Lists use square brackets `[1, 2]`, and tuples use parentheses `(1, 2)`.\n3. **Performance**: Tuples are generally faster and consume slightly less memory because of their read-only state.\n4. **Use Case**: Use lists for data sets that need to change dynamically. Use tuples for static configurations, dictionary keys, or function returns."
                },
                {
                    "question": "What is OOPs?",
                    "answer": "OOPs (Object-Oriented Programming) is a programming paradigm built around 'objects' (instances of classes) rather than 'actions' or 'functions'. It structures software code into reusable blueprints. Its four core pillars are:\n\n1. **Encapsulation**: Bundling data and code inside a class, hiding internal states.\n2. **Inheritance**: Deriving new classes from parent ones.\n3. **Polymorphism**: Allowing methods to execute differently depending on the object.\n4. **Abstraction**: Concealing complex execution details and exposing only what is necessary."
                },
                {
                    "question": "What is recursion?",
                    "answer": "Recursion is a programming technique where a function calls itself, directly or indirectly, to solve a larger problem by breaking it down into smaller sub-problems. A recursive function must contain two essential parts:\n\n1. **Base Case**: The termination condition that yields a direct result without recursive calls. It prevents infinite execution and StackOverflow errors.\n2. **Recursive Step**: The block where the function invokes itself with a smaller, modified argument, steadily approaching the base case."
                }
            ]
            
            documents = []
            embeddings = []
            metadatas = []
            ids = []
            
            for i, qa in enumerate(presets):
                q = qa["question"]
                a = qa["answer"]
                
                # Generate embedding for the question to match semantic intent
                embedding = self.model.encode(q).tolist()
                
                documents.append(q)
                embeddings.append(embedding)
                metadatas.append({"answer": a, "question": q, "source": "Predefined QA"})
                ids.append(f"preset_{i}")
                
            self.preset_collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            print(f"[System] Successfully loaded {len(presets)} QA pairs into ChromaDB.")

    def add_document_chunks(self, filename, chunks):
        """Indexes text chunks of uploaded files into the dynamic collection."""
        if not chunks:
            return
            
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        # Batch-encode chunks for optimal performance
        embeddings_list = self.model.encode(chunks).tolist()
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(chunk_id)
            embeddings.append(embeddings_list[i])
            documents.append(chunk)
            metadatas.append({"source": filename, "chunk_index": i})
            
        self.document_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        print(f"[System] Successfully indexed {len(chunks)} chunks from {filename}.")

    def clear_documents(self):
        """Clears all indexed dynamic uploaded files from ChromaDB."""
        count = self.document_collection.count()
        if count > 0:
            results = self.document_collection.get()
            ids = results['ids']
            if ids:
                self.document_collection.delete(ids=ids)
        return count

    def get_stats(self):
        """Returns the number of elements in preset and dynamic collections."""
        return {
            "preset_count": self.preset_collection.count(),
            "doc_count": self.document_collection.count()
        }

    def query_database(self, query_text, mode="Hybrid", top_k=2):
        """Queries vector databases and returns the top semantically relevant matches."""
        query_embedding = self.model.encode(query_text).tolist()
        results = []
        
        # Query predefined QA collection (Q-to-Q semantic mapping)
        if mode in ["Hybrid", "Preset QA Only"]:
            preset_results = self.preset_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            if preset_results and preset_results['ids'] and preset_results['ids'][0]:
                for idx in range(len(preset_results['ids'][0])):
                    dist = preset_results['distances'][0][idx]
                    metadata = preset_results['metadatas'][0][idx]
                    
                    # Map cosine distance to percentage similarity
                    # distance in cosine space = 1 - cosine_similarity
                    similarity = max(0.0, min(100.0, (1.0 - dist) * 100.0))
                    
                    results.append({
                        "content": metadata["answer"],
                        "matched_question": metadata["question"],
                        "source": "Preset Q&A Database",
                        "similarity": similarity,
                        "type": "preset"
                    })
                    
        # Query uploaded documents collection (Q-to-chunk semantic mapping)
        if mode in ["Hybrid", "Uploaded Documents Only"]:
            if self.document_collection.count() > 0:
                doc_results = self.document_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k
                )
                if doc_results and doc_results['ids'] and doc_results['ids'][0]:
                    for idx in range(len(doc_results['ids'][0])):
                        dist = doc_results['distances'][0][idx]
                        metadata = doc_results['metadatas'][0][idx]
                        doc_chunk = doc_results['documents'][0][idx]
                        
                        similarity = max(0.0, min(100.0, (1.0 - dist) * 100.0))
                        
                        results.append({
                            "content": doc_chunk,
                            "source": f"File: {metadata['source']} (Chunk #{metadata['chunk_index']})",
                            "similarity": similarity,
                            "type": "document"
                        })
                        
        # Sort joint results by highest similarity score
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:top_k]


# ==========================================
# 2. DOCUMENT INGESTION LOGIC
# ==========================================

def parse_and_index_file(file_obj):
    """Parses text or PDF files, generates chunks, and updates the vector database."""
    if file_obj is None:
        return "⚠️ Please upload a valid document first.", db_manager.get_stats()
        
    filename = os.path.basename(file_obj.name)
    file_ext = os.path.splitext(filename)[1].lower()
    
    text = ""
    try:
        if file_ext == ".pdf":
            # Extract text from pages of a PDF
            reader = PdfReader(file_obj.name)
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif file_ext == ".txt":
            # Extract text from plain TXT file
            with open(file_obj.name, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            return f"❌ Unsupported format `{file_ext}`. Please upload `.pdf` or `.txt` files.", db_manager.get_stats()
    except Exception as e:
        return f"❌ Error reading file: {str(e)}", db_manager.get_stats()
        
    text = text.strip()
    if not text:
        return "⚠️ The file uploaded does not contain extractable text.", db_manager.get_stats()
        
    # Split text into chunks using overlapping sliding window
    # Size: 600 characters, overlap: 150 characters
    chunk_size = 600
    overlap = 150
    chunks = []
    
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += (chunk_size - overlap)
        
    # Add chunks to Vector Database
    try:
        db_manager.add_document_chunks(filename, chunks)
        
        success_report = (
            f"⚡ **Ingestion Successful!**\n"
            f"📄 **File:** `{filename}`\n"
            f"📏 **Characters:** {len(text):,}\n"
            f"📦 **Vector Chunks:** {len(chunks)}\n"
            f"🚀 *Your document is now embedded and ready for query!*"
        )
        return success_report, db_manager.get_stats()
    except Exception as e:
        return f"❌ Error storing chunks in vector DB: {str(e)}", db_manager.get_stats()


# ==========================================
# 3. CHAT RETRIEVAL & RESPONSE GENERATION
# ==========================================

def execute_rag_chat(user_message, chat_history, search_mode, min_similarity, top_k):
    """Executes RAG retrieval flow and yields streaming bot responses with typing animation."""
    if not user_message.strip():
        yield "", chat_history
        return
        
    if chat_history is None:
        chat_history = []
        
    # 1. Append empty bot bubble representing loading / thinking state
    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": "🧠 Searching vector database..."})
    yield "", chat_history
    time.sleep(0.4) # Brief pause for responsive realism
    
    # 2. Query database for semantic matches
    try:
        results = db_manager.query_database(user_message, mode=search_mode, top_k=top_k)
    except Exception as e:
        chat_history[-1] = {"role": "assistant", "content": f"❌ Database search error: {str(e)}"}
        yield "", chat_history
        return
        
    # 3. Handle case where no relevant chunks are found
    if not results:
        no_match_text = (
            "🤖 **AI Assistant:**\n\n"
            "I searched the vector database but couldn't find any relevant answers or document chunks.\n\n"
            "💡 *Tips: Try rephrasing your question or upload a PDF/TXT document in the sidebar to expand my knowledge!*"
        )
        
        # Typing simulation
        typed = ""
        for word in no_match_text.split(" "):
            typed += word + " "
            chat_history[-1] = {"role": "assistant", "content": typed.strip()}
            time.sleep(0.02)
            yield "", chat_history
        return
        
    # 4. Process matches based on similarity threshold
    best_match = results[0]
    best_score = best_match['similarity']
    
    bot_response = ""
    
    if best_score < min_similarity:
        # Low confidence match
        bot_response += (
            f"⚠️ **Low Semantic Confidence Match ({best_score:.1f}% similarity)**\n"
            f"I found some related information, but it falls below your similarity threshold limit ({min_similarity}%):\n\n"
            f"📁 **Closest Source:** {best_match['source']}\n"
            f"📝 **Retrieved Content:**\n"
            f"```text\n{best_match['content']}\n```\n\n"
            f"💬 *Please adjust your similarity slider in the sidebar, or provide more specific keywords!*"
        )
    else:
        # High confidence retrieval success
        bot_response += (
            f"✨ **RAG Retrieval Success!** (Match Score: **{best_score:.1f}%**)\n"
            f"📍 **Source:** `{best_match['source']}`\n\n"
            f"✏️ **Answer:**\n"
            f"{best_match['content']}\n\n"
        )
        
        # Display other reference matches if top_k > 1 and they exist
        if len(results) > 1:
            bot_response += "🗳️ **Alternative Reference Found:**\n"
            for r in results[1:]:
                content_preview = r['content'][:100].replace('\n', ' ') + "..."
                bot_response += f"- **[{r['source']} - Match: {r['similarity']:.1f}%]**: *\"{content_preview}\"*\n"
                
    # 5. Yield response word-by-word with a futuristic streaming animation
    typed = ""
    for chunk in bot_response.split(" "):
        typed += chunk + " "
        chat_history[-1] = {"role": "assistant", "content": typed.strip()}
        time.sleep(0.02)  # Control speed of streaming typewriter effect
        yield "", chat_history


# ==========================================
# 4. INITIALIZE INSTANCES & STATS HELPERS
# ==========================================

# Initialize Vector database manager persistent directory
db_manager = VectorDBManager(persist_directory="./chroma_db")

def clear_upload_documents():
    """Wipes out custom uploaded documents and resets stats widgets."""
    deleted_count = db_manager.clear_documents()
    current_stats = db_manager.get_stats()
    stats_markdown = (
        f"📚 **Predefined QA Pairs:** `{current_stats['preset_count']}`\n\n"
        f"📄 **Uploaded PDF Chunks:** `{current_stats['doc_count']}`"
    )
    return "🗑️ All custom indexed documents deleted successfully!", stats_markdown

def format_db_stats():
    """Generates a beautifully formatted Markdown representation of database metrics."""
    stats = db_manager.get_stats()
    return (
        f"📚 **Predefined QA Pairs:** `{stats['preset_count']}`\n\n"
        f"📄 **Uploaded PDF Chunks:** `{stats['doc_count']}`"
    )

def quick_select_query(question):
    """Sets text input box to selected example."""
    return question


# ==========================================
# 5. DYNAMIC MODERN DESIGN SYSTEM (CSS/THEME)
# ==========================================

# Design system definition leveraging Google Fonts 'Outfit' and deep glowing gradients
cyber_theme = gr.themes.Soft(
    primary_hue="purple",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "sans-serif"],
).set(
    body_background_fill="#07080d",
    body_background_fill_dark="#07080d",
    block_background_fill="#0e1017",
    block_background_fill_dark="#0e1017",
    block_border_width="1px",
    block_border_color="rgba(185, 103, 255, 0.15)",
    button_primary_background_fill="linear-gradient(90deg, #8b5cf6, #06b6d4)",
    button_primary_background_fill_dark="linear-gradient(90deg, #8b5cf6, #06b6d4)",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    checkbox_label_background_fill="#0b0c13",
    checkbox_label_background_fill_dark="#0b0c13",
)

# Deep styled overrides for glassmorphic elements, chatbot glowing bubbles, and responsive tags
custom_css = """
body, .gradio-container {
    background-color: #07080d !important;
}

/* Glassmorphism containers with subtle neon outlines */
.glass-box {
    background: rgba(14, 16, 23, 0.8) !important;
    border: 1px solid rgba(139, 92, 246, 0.15) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5) !important;
    padding: 16px !important;
}

/* Main title styling */
h1 {
    font-family: 'Outfit', sans-serif !important;
}

/* Glowing chatbot custom styles */
.chatbot-container {
    border: 1px solid rgba(6, 182, 212, 0.2) !important;
    border-radius: 16px !important;
    background: rgba(10, 11, 16, 0.95) !important;
    box-shadow: inset 0 0 25px rgba(139, 92, 246, 0.05) !important;
}

/* Customize scrollbars for premium look */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #07080d;
}
::-webkit-scrollbar-thumb {
    background: #8b5cf6;
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: #06b6d4;
}

/* Pill / Chip example buttons styling */
.pill-button {
    background: rgba(139, 92, 246, 0.08) !important;
    border: 1px solid rgba(139, 92, 246, 0.25) !important;
    border-radius: 20px !important;
    color: #c084fc !important;
    transition: all 0.2s ease-in-out !important;
    font-size: 0.9rem !important;
    padding: 6px 14px !important;
    text-align: left !important;
}
.pill-button:hover {
    background: rgba(6, 182, 212, 0.15) !important;
    border-color: #06b6d4 !important;
    color: #22d3ee !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(6, 182, 212, 0.2) !important;
}

/* Dynamic status panel with custom glowing accent */
.status-panel {
    background: linear-gradient(180deg, rgba(6, 182, 212, 0.05) 0%, rgba(139, 92, 246, 0.05) 100%) !important;
    border-left: 4px solid #06b6d4 !important;
    padding: 12px !important;
    border-radius: 4px 12px 12px 4px !important;
}
"""

# ==========================================
# 6. GRADIO FRONTEND INTERFACE BUILD
# ==========================================

with gr.Blocks(title="AI Chatbot using RAG") as demo:
    
    # 6.1 Header Layout
    gr.HTML(
        """
        <div style="text-align: center; margin-top: 15px; margin-bottom: 25px;">
            <h1 style="font-size: 2.8rem; font-weight: 800; background: linear-gradient(90deg, #00f3ff, #b967ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-shadow: 0 0 35px rgba(185, 103, 255, 0.2); margin-bottom: 5px; font-family: 'Outfit', sans-serif;">
                🤖 AI Chatbot using RAG
            </h1>
            <p style="font-size: 1.15rem; color: #94a3b8; font-weight: 500; letter-spacing: 0.5px; margin-top: 0px;">
                🚀 Semantic Search Powered Assistant • Embeddings • ChromaDB
            </p>
            <div style="width: 120px; height: 4px; background: linear-gradient(90deg, #00f3ff, #b967ff); margin: 15px auto; border-radius: 2px;"></div>
        </div>
        """
    )
    
    # 6.2 Body Layout
    with gr.Row():
        
        # Left Column: Ingestion & Control Settings
        with gr.Column(scale=1, elem_classes=["glass-box"]):
            
            gr.HTML("<h3 style='color: #00f3ff; margin-top: 0px; font-family: Outfit;'>📂 Dynamic Document Ingestion</h3>")
            
            # File Upload Input
            file_uploader = gr.File(
                label="Upload Custom Text or PDF File",
                file_types=[".pdf", ".txt"],
                elem_id="document-uploader"
            )
            
            # Ingestion Log Monitor
            upload_status = gr.Markdown(
                "💡 *Ready to ingest files. Supported formats: .pdf, .txt*",
                elem_classes=["status-panel"]
            )
            
            gr.HTML("<hr style='border: 0; height: 1px; background: rgba(185, 103, 255, 0.15); margin: 20px 0;'>")
            
            # Retrieval Parameters Configuration
            gr.HTML("<h3 style='color: #b967ff; font-family: Outfit;'>⚙️ RAG Retrieval Parameters</h3>")
            
            # RAG Search Mode Mode Select
            rag_mode = gr.Radio(
                choices=["Hybrid", "Preset QA Only", "Uploaded Documents Only"],
                value="Hybrid",
                label="Search Context Mode",
                info="Choose where to search for context"
            )
            
            # Top-K slider
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=4,
                value=2,
                step=1,
                label="Top K Matches",
                info="Number of relevant chunks to retrieve"
            )
            
            # Similarity Threshold Slider
            threshold_slider = gr.Slider(
                minimum=0,
                maximum=100,
                value=35,
                step=5,
                label="Similarity Confidence Threshold (%)",
                info="Lower score matches will be flagged as low confidence"
            )
            
            gr.HTML("<hr style='border: 0; height: 1px; background: rgba(185, 103, 255, 0.15); margin: 20px 0;'>")
            
            # Vector Store Metadata & Telemetry Statistics
            gr.HTML("<h3 style='color: #00f3ff; font-family: Outfit;'>📊 Vector Database Telemetry</h3>")
            db_stats_panel = gr.Markdown(format_db_stats())
            
            # Clear Custom Docs Button
            btn_clear_docs = gr.Button("🗑️ Clear Uploaded Documents", variant="secondary")
            clear_docs_status = gr.Markdown("")
            
        # Right Column: Main Chat Panel
        with gr.Column(scale=2, elem_classes=["glass-box"]):
            gr.HTML("<h3 style='color: #b967ff; margin-top: 0px; font-family: Outfit;'>💬 Interactive Chat Terminal</h3>")
            
            # Chatbot component (bubble_full_width is deprecated in latest Gradio versions)
            chatbot = gr.Chatbot(
                label="RAG Discussion Stream",
                height=450,
                elem_classes=["chatbot-container"]
            )
            
            # Textbox for Input Query
            with gr.Row():
                input_query = gr.Textbox(
                    placeholder="Ask me anything (e.g., What is Python? or query uploaded PDF details)...",
                    show_label=False,
                    scale=5,
                    elem_id="query-box"
                )
                btn_send = gr.Button("✈️ Send", variant="primary", scale=1)
                
            # Clear Conversation Thread
            btn_clear_chat = gr.ClearButton([chatbot, input_query], value="🔄 Reset Chat Thread", variant="secondary")
            
            # Quick-select Preset Chips
            gr.HTML("<p style='color: #94a3b8; font-weight: 600; margin-bottom: 5px; font-size: 0.9rem; font-family: Outfit;'>💡 Preset Q&A Quick-Select Examples:</p>")
            
            with gr.Row():
                example_q1 = gr.Button("What is Python?", elem_classes=["pill-button"])
                example_q2 = gr.Button("Explain inheritance", elem_classes=["pill-button"])
                example_q3 = gr.Button("What is machine learning?", elem_classes=["pill-button"])
            
            with gr.Row():
                example_q4 = gr.Button("List vs Tuple", elem_classes=["pill-button"])
                example_q5 = gr.Button("What is OOPs?", elem_classes=["pill-button"])
                example_q6 = gr.Button("What is recursion?", elem_classes=["pill-button"])

    # 6.3 Interactions & Logic Hookups
    
    # Hook up preset quick-select buttons
    example_q1.click(fn=quick_select_query, inputs=example_q1, outputs=input_query)
    example_q2.click(fn=quick_select_query, inputs=example_q2, outputs=input_query)
    example_q3.click(fn=quick_select_query, inputs=example_q3, outputs=input_query)
    example_q4.click(fn=quick_select_query, inputs=example_q4, outputs=input_query)
    example_q5.click(fn=quick_select_query, inputs=example_q5, outputs=input_query)
    example_q6.click(fn=quick_select_query, inputs=example_q6, outputs=input_query)
    
    # File ingestion trigger
    file_uploader.upload(
        fn=parse_and_index_file,
        inputs=[file_uploader],
        outputs=[upload_status, db_stats_panel]
    )
    
    # Delete custom documents trigger
    btn_clear_docs.click(
        fn=clear_upload_documents,
        outputs=[clear_docs_status, db_stats_panel]
    )
    
    # Execute RAG Chat Submit (from send button or pressing enter key)
    btn_send.click(
        fn=execute_rag_chat,
        inputs=[input_query, chatbot, rag_mode, threshold_slider, top_k_slider],
        outputs=[input_query, chatbot]
    )
    input_query.submit(
        fn=execute_rag_chat,
        inputs=[input_query, chatbot, rag_mode, threshold_slider, top_k_slider],
        outputs=[input_query, chatbot]
    )

# Run the app locally
if __name__ == "__main__":
    print("[System] Launching Gradio RAG application local interface...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=cyber_theme,
        css=custom_css
    )
