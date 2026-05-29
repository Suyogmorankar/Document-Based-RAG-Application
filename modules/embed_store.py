# modules/embed_store.py

from langchain_community.vectorstores import FAISS
# CHANGE THIS IMPORT:
from langchain_huggingface import HuggingFaceEmbeddings
import config

def get_embedding_model():
    # Downloads a small, fast 30MB model that runs locally for free
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_and_save_vectorstore(chunks):
    if not chunks:
        raise ValueError("ERROR: Received 0 text chunks!")

    print(f"Embedding {len(chunks)} text chunks locally for free...")
    embeddings = get_embedding_model() # <--- LOCAL FREE MODEL
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(config.VECTORSTORE_DIR)
    print("Vectorstore successfully built.")

def load_vectorstore():
    embeddings = get_embedding_model() # <--- LOCAL FREE MODEL
    return FAISS.load_local(
        folder_path=config.VECTORSTORE_DIR,
        embeddings=embeddings,
        allow_dangerous_deserialization=True 
    )
