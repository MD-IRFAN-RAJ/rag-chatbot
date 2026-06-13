import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

def load_and_split_pdf(pdf_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Loads a PDF document and splits it into chunks.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
    
    print(f"Loading PDF from: {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    print(f"Splitting {len(documents)} pages into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    return chunks

def create_vector_store(chunks, embedding_provider: str, api_key: str = None):
    """
    Creates a local FAISS vector store using the selected embedding provider.
    """
    print(f"Initializing embedding provider: {embedding_provider}...")
    
    if embedding_provider == "gemini":
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Google Gemini API Key is required for Gemini embeddings.")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-2-preview",
            google_api_key=api_key
        )
        
    elif embedding_provider == "openai":
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API Key is required for OpenAI embeddings.")
        from langchain_openai import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key
        )
        
    elif embedding_provider == "huggingface":
        print("Loading local HuggingFace embeddings (all-MiniLM-L6-v2)...")
        # May take a moment on first execution to download the model
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        
    else:
        raise ValueError(f"Unknown embedding provider: {embedding_provider}")
    
    print("Building FAISS index from chunks...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("FAISS index successfully built.")
    return vector_store

def get_qa_chain(vector_store, llm_provider: str, llm_model: str, api_key: str = None, temperature: float = 0.0):
    """
    Configures the LLM and retriever into a strict RetrievalQA chain.
    """
    print(f"Configuring LLM provider: {llm_provider} (model: {llm_model})...")
    
    if llm_provider == "gemini":
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Google Gemini API Key is required.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=llm_model,
            google_api_key=api_key,
            temperature=temperature
        )
        
    elif llm_provider == "openai":
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API Key is required.")
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=llm_model,
            openai_api_key=api_key,
            temperature=temperature
        )
        
    elif llm_provider == "groq":
        if not api_key:
            api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Groq API Key is required.")
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model_name=llm_model,
            groq_api_key=api_key,
            temperature=temperature
        )
        
    else:
        raise ValueError(f"Unknown LLM provider: {llm_provider}")
    
    # Define the custom prompt enforcing grounding rules
    # We explicitly instruct the LLM to return exactly "Not found in document" when not grounded.
    prompt_template = """You are a helpful and strict assistant for question-answering tasks.
Answer the question using ONLY the provided context.
If the answer to the question cannot be answered using the provided context, you must reply with exactly "Not found in document". Do not try to make up, extrapolate, or infer the answer using any outside knowledge. Do not say anything else.

Context:
{context}

Question:
{question}

Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Set up retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    # Wire retriever into RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return qa_chain
