# app.py

import streamlit as st
from modules.embed_store import load_vectorstore
from modules.qa_engine import build_qa_chain

st.title("🧠 Apple's 'The Illusion of Thinking' - RAG Chatbot")

query = st.text_input("Ask a question about the paper:")

if query:
    vectorstore = load_vectorstore()
    qa_chain = build_qa_chain(vectorstore)
    result = qa_chain(query)
    st.write("### Answer:")
    st.write(result["result"])
    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.write(doc.metadata.get("source", "Unknown"))
