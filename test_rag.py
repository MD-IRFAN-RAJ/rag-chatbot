import os
import argparse
from dotenv import load_dotenv
from generate_sample_pdf import create_sample_pdf
from rag_pipeline import load_and_split_pdf, create_vector_store, get_qa_chain

# Load environment variables from a .env file if present
load_dotenv()

def run_tests(provider, model, api_key, embedding_provider, pdf_path):
    print("=" * 60)
    print(" RAG CHATBOT GROUNDING TEST RUNNER")
    print("=" * 60)
    print(f"LLM Provider:       {provider}")
    print(f"LLM Model:          {model}")
    print(f"Embedding Provider: {embedding_provider}")
    print(f"PDF Source:         {pdf_path}")
    print("=" * 60)

    # 1. Generate sample PDF if it doesn't exist
    if pdf_path == "quantum_project_aurora.pdf" and not os.path.exists(pdf_path):
        create_sample_pdf(pdf_path)

    # 2. Run the RAG loading and splitting
    try:
        chunks = load_and_split_pdf(pdf_path)
    except Exception as e:
        print(f"Error loading and splitting PDF: {e}")
        return

    # 3. Create Vector Store
    try:
        vector_store = create_vector_store(chunks, embedding_provider, api_key)
    except Exception as e:
        print(f"Error creating vector store: {e}")
        print("Please check your API key and network connection.")
        return

    # 4. Wire up QA Chain
    try:
        qa_chain = get_qa_chain(
            vector_store=vector_store,
            llm_provider=provider,
            llm_model=model,
            api_key=api_key,
            temperature=0.0
        )
    except Exception as e:
        print(f"Error building QA chain: {e}")
        return

    # 5. Define 5 test questions (4 grounded, 1 not grounded)
    test_questions = [
        {
            "id": 1,
            "q": "When was Project Aurora initiated and by whom?",
            "expected_grounded": True
        },
        {
            "id": 2,
            "q": "What is the operating temperature of the Aurora-Q1 processor?",
            "expected_grounded": True
        },
        {
            "id": 3,
            "q": "What encryption protocol does Project Aurora use?",
            "expected_grounded": True
        },
        {
            "id": 4,
            "q": "Who is the lead scientist of Project Aurora?",
            "expected_grounded": True
        },
        {
            "id": 5,
            "q": "What are the core operating parameters of Project Polaris?",
            "expected_grounded": False
        }
    ]

    print("\nStarting evaluation questions...")
    print("-" * 60)

    success_count = 0
    for item in test_questions:
        q_idx = item["id"]
        q_text = item["q"]
        is_grounded = item["expected_grounded"]

        print(f"\n[Question {q_idx}] {q_text}")
        
        try:
            # Query the RAG chain
            response = qa_chain.invoke({"query": q_text})
            answer = response["result"].strip()
            
            print(f"Answer:     {answer}")
            
            # Grounding checks
            if not is_grounded:
                # Expecting anti-hallucination safeguard "Not found in document"
                if "not found in document" in answer.lower():
                    print("Status:     PASSED (Correctly flagged as 'Not found in document')")
                    success_count += 1
                else:
                    print("Status:     FAILED (Hallucinated or did not return 'Not found in document')")
            else:
                # Expecting grounded answer, not empty / "not found"
                if "not found in document" in answer.lower():
                    print("Status:     FAILED (Answer is in the document but returned 'Not found in document')")
                else:
                    print("Status:     PASSED (Answer retrieved successfully)")
                    success_count += 1
                    
        except Exception as e:
            print(f"Status:     ERROR executing query: {e}")
            
    print("\n" + "=" * 60)
    print(f"TEST RUN COMPLETE: {success_count}/{len(test_questions)} passed.")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test RAG Chatbot Grounding and Anti-Hallucination")
    parser.add_argument("--provider", type=str, default="gemini", choices=["gemini", "openai", "groq"],
                        help="LLM provider (default: gemini)")
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model name. If omitted, provider defaults are used (gemini-3.1-pro-preview / gpt-4o-mini / llama3-8b-8192)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key for the selected provider (falls back to env vars if not specified)")
    parser.add_argument("--embeddings", type=str, default="gemini", choices=["gemini", "openai", "huggingface"],
                        help="Embeddings provider (default: gemini)")
    parser.add_argument("--pdf", type=str, default="quantum_project_aurora.pdf",
                        help="Path to the PDF to test (default: quantum_project_aurora.pdf)")

    args = parser.parse_args()

    # Map default models if not provided
    model_map = {
        "gemini": "gemini-3.1-pro-preview",
        "openai": "gpt-4o-mini",
        "groq": "llama3-8b-8192"
    }
    
    selected_model = args.model if args.model else model_map[args.provider]
    
    # Resolve API Key from argument, env variable, or ask for input
    api_key_env_var = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY"
    }
    
    selected_key = args.api_key
    if not selected_key:
        env_var_name = api_key_env_var[args.provider]
        selected_key = os.getenv(env_var_name)
        
    if not selected_key and args.embeddings == args.provider:
        # If no key found, prompt user or warn
        print(f"WARNING: No API key found for {args.provider}. Please specify via --api-key or environment variable {api_key_env_var[args.provider]}.")

    run_tests(
        provider=args.provider,
        model=selected_model,
        api_key=selected_key,
        embedding_provider=args.embeddings,
        pdf_path=args.pdf
    )
