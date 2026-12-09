# app.py

import os

import streamlit as st
import config
from modules.embed_store import create_and_save_vectorstore, load_vectorstore
from modules.load_data import load_and_split_pdf
from modules.qa_engine import build_qa_chain

st.title("🧠 AutomationEdge 'Intelligent Document Analyser' - RAG Chatbot")

query = st.text_input("Ask a question about the paper:")

if not os.path.exists(config.VECTORSTORE_DIR):
    chunks = load_and_split_pdf()
    create_and_save_vectorstore(chunks)

@st.cache_resource
def load_chain():
    vectorstore = load_vectorstore()
    return build_qa_chain(vectorstore)


if query:
    qa_chain = load_chain()
    result = qa_chain(query)
    st.write("### Answer:")
    st.write(result["result"])
    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.write(doc.metadata.get("source", "Unknown"))
