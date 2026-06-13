import streamlit as st
import os
import tempfile
from generate_sample_pdf import create_sample_pdf
from rag_pipeline import load_and_split_pdf, create_vector_store, get_qa_chain

# -------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -------------------------------------------------------------
st.set_page_config(
    page_title="RAG Chatbot with LangChain",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich dark mode aesthetics
st.markdown("""
    <style>
        /* Base page styling */
        .stApp {
            background-color: #0b0f19;
            color: #f3f4f6;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0f172a !important;
            border-right: 1px solid #1e293b;
        }
        
        /* Premium Title Card styling */
        .title-banner {
            background: linear-gradient(135deg, #1e1b4b 0%, #311042 100%);
            border: 1px solid #4338ca;
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        }
        .title-banner h1 {
            margin: 0;
            font-size: 2.2rem;
            background: linear-gradient(to right, #a5b4fc, #e9d5ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }
        .title-banner p {
            margin: 8px 0 0 0;
            color: #9ca3af;
            font-size: 1rem;
        }

        /* Glassmorphic card styling for onboarding and sources */
        .custom-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 15px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        .custom-card h3 {
            color: #c084fc;
            margin-top: 0;
            font-weight: 600;
        }
        
        /* Button overrides */
        .stButton>button {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.6rem 1.2rem !important;
            font-weight: 600 !important;
            width: 100%;
            transition: all 0.3s ease !important;
        }
        .stButton>button:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
        }
        
        /* Source text card styling */
        .source-tag {
            background-color: #1e293b;
            color: #38bdf8;
            border: 1px solid #0284c7;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-family: monospace;
            display: inline-block;
            margin-bottom: 4px;
        }
        
        .source-content {
            background-color: #0f172a;
            border-left: 3px solid #8b5cf6;
            padding: 8px 12px;
            margin: 8px 0;
            font-size: 0.85rem;
            color: #d1d5db;
            border-radius: 0 4px 4px 0;
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "indexed_pdf_name" not in st.session_state:
    st.session_state.indexed_pdf_name = None

# -------------------------------------------------------------
# HEADER SECTION
# -------------------------------------------------------------
st.markdown("""
    <div class="title-banner">
        <h1>🔍 LangChain RAG Chatbot</h1>
        <p>Upload a PDF document, build a FAISS vector store, and ask questions. Supported by strict anti-hallucination prompts.</p>
    </div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# SIDEBAR / CONFIGURATION
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    # Provider Selection
    llm_provider = st.selectbox(
        "LLM Provider",
        options=["gemini", "openai", "groq"],
        index=0,
        help="Select the AI platform to generate answers."
    )
    
    # Map models based on provider selection
    if llm_provider == "gemini":
        model_options = ["gemini-3.1-pro-preview", "gemini-2.5-flash"]
        env_key = "GEMINI_API_KEY"
    elif llm_provider == "openai":
        model_options = ["gpt-4o-mini", "gpt-4o"]
        env_key = "OPENAI_API_KEY"
    else:  # groq
        model_options = ["llama3-8b-8192", "mixtral-8x7b-32768", "gemma2-9b-it"]
        env_key = "GROQ_API_KEY"
        
    llm_model = st.selectbox("LLM Model", options=model_options, index=0)
    
    # API Key Input
    # Attempt to retrieve from system environment variables first
    default_key = os.getenv(env_key, "")
    api_key = st.text_input(
        f"{llm_provider.capitalize()} API Key",
        value=default_key,
        type="password",
        help=f"If left blank, the app will try to read the {env_key} environment variable."
    )
    
    st.markdown("---")
    st.markdown("### 🔠 Embeddings & Splitter")
    
    # Embeddings Provider Selection
    embeddings_provider = st.selectbox(
        "Embeddings Provider",
        options=["gemini", "openai", "huggingface"],
        index=0,
        help="Select model used to embed text chunks. 'huggingface' runs locally on your CPU."
    )
    
    # Chunking Controls
    chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=2000, value=500, step=100)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=500, value=50, step=10)
    
    st.markdown("---")
    st.markdown("### 📄 Document Source")
    
    doc_source = st.radio(
        "Select Document Source",
        options=["Use Sample PDF (Project Aurora)", "Upload Custom PDF"],
        index=0
    )
    
    uploaded_file = None
    if doc_source == "Upload Custom PDF":
        uploaded_file = st.file_uploader("Upload PDF Document", type="pdf")
    
    # Process PDF button
    process_btn = st.button("🚀 Process & Index Document")

# -------------------------------------------------------------
# CORE LOGIC: PROCESS & INDEX
# -------------------------------------------------------------
if process_btn:
    # Validate API Key if using remote embeddings
    active_key = api_key if api_key else os.getenv(env_key)
    
    if embeddings_provider in ["gemini", "openai"] and not active_key:
        st.error(f"❌ API Key is required for {embeddings_provider} embeddings. Please enter it in the sidebar.")
    else:
        with st.status("Processing document...", expanded=True) as status:
            try:
                # 1. Establish path to PDF
                if doc_source == "Use Sample PDF (Project Aurora)":
                    pdf_path = "quantum_project_aurora.pdf"
                    if not os.path.exists(pdf_path):
                        status.update(label="Generating sample PDF...", state="running")
                        create_sample_pdf(pdf_path)
                    pdf_name = "quantum_project_aurora.pdf"
                else:
                    if uploaded_file is None:
                        st.error("Please upload a PDF file first.")
                        st.stop()
                    
                    # Save uploaded file to a temporary file
                    status.update(label="Saving uploaded PDF...", state="running")
                    temp_dir = tempfile.mkdtemp()
                    pdf_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(pdf_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    pdf_name = uploaded_file.name
                
                # 2. Load and Split
                status.update(label="Splitting document into chunks...", state="running")
                chunks = load_and_split_pdf(pdf_path, chunk_size, chunk_overlap)
                
                # 3. Embed and Index in FAISS
                status.update(label=f"Embedding and building FAISS store using {embeddings_provider}...", state="running")
                vector_store = create_vector_store(chunks, embeddings_provider, active_key)
                
                # 4. Save to session state
                st.session_state.vector_store = vector_store
                st.session_state.indexed_pdf_name = pdf_name
                
                # 5. Wire up the RetrievalQA chain
                status.update(label=f"Initializing RetrievalQA chain with {llm_provider}...", state="running")
                qa_chain = get_qa_chain(
                    vector_store=vector_store,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    api_key=active_key,
                    temperature=0.0
                )
                st.session_state.qa_chain = qa_chain
                
                status.update(label="Document successfully indexed and ready!", state="complete")
                st.success(f"🟢 Successfully indexed **{pdf_name}** with {embeddings_provider} embeddings!")
                
                # Clear chat history when indexing a new document
                st.session_state.messages = []
                
            except Exception as e:
                status.update(label="Error processing document!", state="error")
                st.error(f"Failed to process document. Error details: {e}")

# -------------------------------------------------------------
# MAIN APP BODY: CHAT INTERFACE & ONBOARDING
# -------------------------------------------------------------

# If no QA chain is configured, show onboarding helper cards
if st.session_state.qa_chain is None:
    st.markdown("""
        <div class="custom-card">
            <h3>👋 Welcome to the RAG Chatbot!</h3>
            <p>To start asking questions about your PDF, follow these quick steps:</p>
            <ol>
                <li>Select your <b>LLM Provider</b> (Google Gemini is the default) in the sidebar.</li>
                <li>Enter your <b>API Key</b> (or make sure the corresponding environment variable is set).</li>
                <li>Select a document source (the pre-defined <b>Project Aurora</b> sample is perfect for a quick test!).</li>
                <li>Click the <b>🚀 Process & Index Document</b> button in the sidebar.</li>
            </ol>
            <p>Once indexed, a conversational interface will open here, allowing you to ask questions grounded strictly to the document content.</p>
        </div>
        
        <div class="custom-card">
            <h3>🛡️ Grounding & Anti-Hallucination Design</h3>
            <p>This system is built to strictly prevent hallucinations. The retriever uses <b>FAISS</b> vector search to find relevant context, and passing it to the language model with an instruction: 
            <i>"If the answer is not present in the context, reply with exactly 'Not found in document'".</i></p>
            <p>Try indexing the sample PDF and ask:
            <ul>
                <li><i>"What is the operating temperature of the Aurora-Q1 processor?"</i> (Will return the correct temperature from the document).</li>
                <li><i>"What is the capital of France?"</i> (Will return <b>Not found in document</b>).</li>
            </ul>
            </p>
        </div>
    """, unsafe_allow_html=True)
else:
    # Display index information
    st.info(f"📁 **Active Document:** `{st.session_state.indexed_pdf_name}` | 🤖 **Model:** `{llm_model}`")
    
    # Clear history button
    col1, col2 = st.columns([0.85, 0.15])
    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
            
    # Render chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("🔍 Show retrieved sources for this answer"):
                    for idx, doc in enumerate(message["sources"]):
                        page_num = doc.metadata.get('page', 0) + 1
                        st.markdown(f'<div class="source-tag">Source {idx+1} — Page {page_num}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="source-content">{doc.page_content}</div>', unsafe_allow_html=True)

    # Chat input
    if user_query := st.chat_input("Ask a question about the document..."):
        # Display user message
        st.chat_message("user").markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        # Display assistant loading state
        with st.chat_message("assistant"):
            response_container = st.empty()
            
            with st.spinner("Analyzing document and generating answer..."):
                try:
                    # Invoke the LangChain RetrievalQA chain
                    result = st.session_state.qa_chain.invoke({"query": user_query})
                    
                    answer = result["result"]
                    source_docs = result.get("source_documents", [])
                    
                    # Display the response
                    response_container.markdown(answer)
                    
                    # Render sources if available and answer is grounded
                    if source_docs and "not found in document" not in answer.lower():
                        with st.expander("🔍 Show retrieved sources for this answer"):
                            for idx, doc in enumerate(source_docs):
                                page_num = doc.metadata.get('page', 0) + 1
                                st.markdown(f'<div class="source-tag">Source {idx+1} — Page {page_num}</div>', unsafe_allow_html=True)
                                st.markdown(f'<div class="source-content">{doc.page_content}</div>', unsafe_allow_html=True)
                    
                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_docs
                    })
                    
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error answering your question. Details: {e}"
                    response_container.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
