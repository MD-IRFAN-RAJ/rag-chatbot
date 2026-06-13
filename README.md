# LangChain FAISS RAG Chatbot

An elegant, production-ready Retrieval-Augmented Generation (RAG) Chatbot built with **LangChain**, **FAISS**, and **Streamlit**. 

This application allows users to upload any PDF document (or use a built-in fictional sample), index it into a local vector database, and converse with a chatbot that is strictly grounded in the document. If the chatbot cannot find the answer in the document, it is programmed to say **"Not found in document"** instead of hallucinating.

---

## 🌟 Key Features

- **Multi-LLM Integration**: Seamless support for **Google Gemini**, **OpenAI**, and **Groq** (using models like `gemini-3.1-pro-preview`, `gpt-4o-mini`, and `llama3-8b-8192`).
- **Flexible Embeddings**: Use remote embeddings (Google Gemini or OpenAI) for speed, or run **HuggingFace** embeddings (`all-MiniLM-L6-v2`) locally on your CPU.
- **Strict Grounding (Anti-Hallucination)**: Custom prompt engineering forces the model to respond with exactly *"Not found in document"* if the information isn't present in the retrieved chunks.
- **Interactive Source Verification**: The Streamlit interface displays the exact pages and content snippets retrieved from the PDF for transparency.
- **Premium User Experience**: Designed with a glassmorphic dark theme, custom status loaders, dynamic chat bubbles, and an onboarding guide.
- **Automated Test Suite**: Includes a CLI test suite to run 5 standardized questions (4 grounded, 1 not grounded) to verify accuracy.

---

## ⚙️ Architecture Pipeline

```
[ PDF Document ] 
       │
       ▼ (PyPDFLoader)
[ Pages Loaded ] 
       │
       ▼ (RecursiveCharacterTextSplitter)
[ Text Chunks ] 
       │
       ▼ (Gemini / OpenAI / HuggingFace Embeddings)
[ Vector Index ] ───> [ FAISS Local Store ]
                            │
                            ▼ (Retriever: similarity search, k=3)
                      [ Context Chunks ] 
                            │
                            ▼ (Custom Grounding Prompt + LLM)
                      [ Grounded AI Response ]
```

---

## 🚀 Getting Started

### 1. Prerequisites
Make sure you have Python 3.9+ installed.

### 2. Clone and Setup
Clone the repository and navigate to the folder:
```bash
git clone <your-repo-link>
cd RAG
```

Create a virtual environment and activate it:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Running the Automated Tests
The repository includes a test script (`test_rag.py`) that evaluates the RAG pipeline on 5 questions: 4 are explicitly in the sample document, and 1 is a trick question.

First, generate the sample PDF and run the tests (specify your API key as an argument or set it as an environment variable):

```bash
# Using Google Gemini (Free tier available)
python test_rag.py --provider gemini --api-key YOUR_GEMINI_API_KEY

# Using OpenAI
python test_rag.py --provider openai --api-key YOUR_OPENAI_API_KEY --embeddings openai
```

The output will display the answers and show whether the system successfully avoided hallucination (returning `"Not found in document"` for question 5).

### 4. Running the Web Application
Launch the interactive Streamlit chatbot:
```bash
streamlit run app.py
```
A browser window should open automatically at `http://localhost:8501`.

1. Paste your API Key in the sidebar.
2. Select your Model and Embeddings.
3. Click **Process & Index Document** (defaults to the Project Aurora sample PDF, or upload your own).
4. Start chatting!

---

## 🛡️ Grounding Prompt Design

To ensure the LLM never hallucinates or uses pre-trained general knowledge, we instruct the model using the following prompt template inside the `RetrievalQA` chain:

```text
You are a helpful and strict assistant for question-answering tasks.
Answer the question using ONLY the provided context.
If the answer to the question cannot be answered using the provided context, you must reply with exactly "Not found in document". Do not try to make up, extrapolate, or infer the answer using any outside knowledge. Do not say anything else.

Context:
{context}

Question:
{question}

Answer:
```

---

## 🧪 Grounding Test Questions & Expected Results

The test suite runs the following questions against the generated **Project Aurora Specifications** document:

1. **"When was Project Aurora initiated and by whom?"**
   * *Expected Answer:* Initiated on November 14, 2028, by the Quantum Dynamics Group. (Grounded)
2. **"What is the operating temperature of the Aurora-Q1 processor?"**
   * *Expected Answer:* Nominal temperature of 0.015 Kelvin (15 mK). (Grounded)
3. **"What encryption protocol does Project Aurora use?"**
   * *Expected Answer:* Aegis-9 encryption protocol (4096-bit lattice-based key pairs). (Grounded)
4. **"Who is the lead scientist of Project Aurora?"**
   * *Expected Answer:* Dr. Elena Vance. (Grounded)
5. **"What are the core operating parameters of Project Polaris?"**
   * *Expected Answer:* **Not found in document** (This is a trick question; Project Polaris is not in the text).
