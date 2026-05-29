# main.py

from modules.load_data import load_and_split_pdf
from modules.embed_store import create_and_save_vectorstore, load_vectorstore
from modules.qa_engine import build_qa_chain
import os
import config

def setup():
    # RESTORED: Prevents duplicate OpenAI embedding charges if the store already exists
    if not os.path.exists(config.VECTORSTORE_DIR) or getattr(config, 'FORCE_REBUILD', False):
        print("Creating vectorstore...")
        chunks = load_and_split_pdf()
        create_and_save_vectorstore(chunks)
    else:
        print("Vectorstore already exists. Loading cached version.")

def run_qa():
    vectorstore = load_vectorstore()
    qa_chain = build_qa_chain(vectorstore)

    while True:
        query = input("\nAsk a question (or type 'exit'): ")
        if query.lower() in ["exit", "quit"]:
            break
        
        # CRITICAL FIX: Replaced legacy function call syntax with the modern .invoke() pipeline
        # Note: If using the modern create_retrieval_chain, change keys to "input" and "answer"
        try:
            # Modern LangChain standard syntax
            result = qa_chain.invoke({"query": query}) 
            
            print("\nAnswer:", result.get("result", result.get("answer")))
            
            # Safely extract sources across old/new LangChain versions
            sources = result.get("source_documents", result.get("context", []))
            print("\nSources:", list(set([doc.metadata.get("source") for doc in sources if doc])))
            
        except Exception as e:
            print(f"\nAn error occurred running the chain: {e}")
            print("Tip: If you updated to modern chains, ensure your input keys match.")

if __name__ == "__main__":
    setup()
    run_qa()
