# modules/qa_engine.py

from langchain_classic.chains import RetrievalQA
#from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
import config

def build_qa_chain(vectorstore):
    # Pro-tip: gpt-4o-mini is faster and significantly cheaper than legacy gpt-4
            # llm = ChatOpenAI(
            #     model_name="gpt-4o-mini", 
            #     temperature=0, 
            #     max_tokens=300,
            #     openai_api_key=config.OPENAI_API_KEY
            # ) 
    llm = Ollama(model="mistral")
    retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)
    
    # FIX: Added input_key="query" to perfectly map with your main.py loop structure
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, 
        retriever=retriever, 
        return_source_documents=True,
        input_key="query" 
    )
    return qa_chain
