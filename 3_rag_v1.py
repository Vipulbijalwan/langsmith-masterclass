# pip install -U langchain langchain-community langchain-groq
# pip install -U langchain-huggingface
# pip install faiss-cpu pypdf sentence-transformers python-dotenv

import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser

# Load ENV
load_dotenv()

# Optional
os.environ["LANGCHAIN_PROJECT"] = "rag-chatbot"

PDF_PATH = "islr.pdf"

# Load PDF
loader = PyPDFLoader(PDF_PATH)

docs = loader.load()

# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

splits = splitter.split_documents(docs)

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector DB
vectorstore = FAISS.from_documents(
    splits,
    embeddings
)

# Retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer ONLY from the provided context. "
        "If answer is not found, say 'I don't know'."
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])

# LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# Format documents
def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )

# Parallel chain
parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

# Final chain
chain = (
    parallel_chain
    | prompt
    | llm
    | StrOutputParser()
)

# Chat loop
print("PDF RAG Ready!")

while True:

    question = input("\nYour Question: ")

    if question.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    answer = chain.invoke(question)

    print("\nAnswer:")
    print(answer)