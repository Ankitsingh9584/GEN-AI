import streamlit as st
import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
import time

from dotenv import load_dotenv
load_dotenv()

## load the Gemini API key (for embeddings only)
gemini_api_key = os.getenv("GEMINI_API_KEY", "")

# Check if vector database already exists in session state to avoid recomputing embeddings
if "vector" not in st.session_state:
    # Display a loading spinner while processing documents
    with st.spinner("Loading documents and creating embeddings..."):
        try:
            # Initialize Gemini embeddings model for converting text to vectors
            st.session_state.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=gemini_api_key)
            # Load documents from the specified URL
            st.session_state.loader = WebBaseLoader("https://docs.smith.langchain.com/")
            st.session_state.docs = st.session_state.loader.load()

            # Split documents into smaller chunks for better retrieval (1000 chars per chunk, 200 char overlap)
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
            # Create FAISS vector store from document chunks and their embeddings
            st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
        except Exception as e:
            # Display error message if document loading fails
            st.error(f"Error loading documents: {str(e)}")
            st.info("Please refresh the page or try again later.")
            # Stop execution to prevent further errors
            st.stop()

# Set the title of the Streamlit app
st.title("Gemini RAG Chat Demo (with Ollama LLM)")

# Initialize Ollama LLM running on localhost:11434 (must be started separately)
llm = Ollama(model="mistral", base_url="http://localhost:11434")

# Function to generate responses using Ollama LLM
def generate_response(prompt_text: str) -> str:
    # Send prompt to Ollama and return the generated response
    response = llm.invoke(prompt_text)
    return response

# Define the prompt template for RAG chain with context and question placeholders
prompt_template_str = """
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question
<context>
{context}
</context>
Question: {input}
"""

# Custom chain class that combines document retrieval with LLM generation
class SimpleChain:
    # Initialize with prompt template and document retriever
    def __init__(self, template_str, retriever):
        self.template = template_str
        self.retriever = retriever
    
    # Invoke method to process user queries through the RAG pipeline
    def invoke(self, inputs):
        # Retrieve relevant documents from vector store based on the input query
        retrieved_docs = self.retriever.invoke(inputs["input"])
        # Combine retrieved documents into a single context string
        context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
        # Format the prompt template with context and user question
        final_prompt = self.template.format(context=context_text, input=inputs["input"])
        # Generate response using Ollama LLM with the formatted prompt
        answer = generate_response(final_prompt)
        return {"answer": answer, "context": retrieved_docs}

# Create a retriever from the FAISS vector store
retriever = st.session_state.vectors.as_retriever()
# Instantiate the custom chain with template and retriever
simple_chain = SimpleChain(prompt_template_str, retriever)

# Create a text input field for user queries
prompt = st.text_input("Input your prompt here")

# Process query if user enters a prompt
if prompt:
    try:
        # Record start time for performance measurement
        start = time.process_time()
        # Invoke the RAG chain with the user's input
        response = simple_chain.invoke({"input": prompt})
        # Print elapsed time to console
        print("Response time :", time.process_time() - start)
        # Display the generated answer in the Streamlit app
        st.write(response['answer'])

        # Create an expandable section to show retrieved context documents
        with st.expander("Document Similarity Search"):
            # Iterate through each retrieved document and display its content
            for doc in response["context"]:
                st.write(doc.page_content)
                st.write("--------------------------------")
    except Exception as e:
        # Display error message if query processing fails
        st.error(f"Error processing query: {str(e)}")
        st.info("Please try again or refresh the page.")
    