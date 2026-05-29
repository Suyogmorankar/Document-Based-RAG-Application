# modules/load_data.py

# CHANGE THIS IMPORT:
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config
import os

def load_and_split_pdf():
    pdf_folder = config.DATA_DIR
    all_documents = []

    # Loop through all .pdf files in the folder
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, filename)
            print(f"Loading: {pdf_path}")
            
            # FIXED: Swapped Unstructured for PyPDFLoader (Fast, Native text extraction)
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            all_documents.extend(documents)

    if not all_documents:
        raise ValueError(f"No PDF files found or loaded in the folder: {pdf_folder}")

    # Split all combined documents using your global config values
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=getattr(config, 'CHUNK_SIZE', 1000),      
        chunk_overlap=getattr(config, 'CHUNK_OVERLAP', 200) 
    )
    chunks = text_splitter.split_documents(all_documents)
    return chunks
