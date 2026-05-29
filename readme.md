# Retrieval-Augmented Generation (RAG) Chatbot for Apple's "The Illusion of Thinking"

This project implements a Retrieval-Augmented Generation (RAG) pipeline using LangChain, OpenAI, and FAISS to answer questions about Apple's paper "The Illusion of Thinking" from your own PDF files.

## Features

- Loads and splits PDF documents into chunks
- Embeds document chunks using OpenAI embeddings
- Stores and retrieves embeddings with FAISS vector store
- Answers user queries using OpenAI GPT (via LangChain)
- Interactive CLI and Streamlit web app interfaces

## Project Structure

- [`app.py`](app.py): Streamlit web app for interactive Q&A
- [`main.py`](main.py): Command-line interface for Q&A
- [`config.py`](config.py): Loads configuration and secrets
- [`modules/load_data.py`](modules/load_data.py): Loads and splits PDFs
- [`modules/embed_store.py`](modules/embed_store.py): Handles vector store creation and loading
- [`modules/qa_engine.py`](modules/qa_engine.py): Builds the retrieval QA chain
- [`data/`](data/): Place your PDF files here (e.g., `the-illusion-of-thinking.pdf`)
- [`vectorstore/`](vectorstore/): Stores FAISS index and metadata
- [`config/config.json`](config/config.json): Store your OpenAI API key and other secrets here

## Setup

1. **Clone the repository** and navigate to the project directory.

2. **Install dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

3. **Add your OpenAI API key:**
    - Create `config/config.json` with the following content:
      ```json
      {
        "OPENAI_API_KEY": "sk-...",
        "DATA_DIR": "data",
        "VECTORSTORE_DIR": "vectorstore"
      }
      ```

4. **Add your PDF(s):**
    - Place `the-illusion-of-thinking.pdf` (or other PDFs) in the `data/` folder.

## Usage

### Command-Line Interface

```sh
python main.py
```
- The script will (re)build the vectorstore and prompt you for questions.

### Streamlit Web App

```sh
streamlit run app.py
```
- Open the provided local URL in your browser to interact with the chatbot.

## Notes

- The first run will process and embed your PDFs. Subsequent runs will reuse the vectorstore unless you modify the setup.
- Ensure your OpenAI API key has sufficient quota.

## References

- [LangChain Documentation](https://python.langchain.com/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [OpenAI API](https://platform.openai.com/docs/)

---

*This project is for research and educational purposes