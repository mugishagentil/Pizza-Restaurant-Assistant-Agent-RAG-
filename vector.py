# vector.py

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load CSV
df = pd.read_csv("realistic_restaurant_reviews.csv")

# Embedding model
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Database location
db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

# Create documents only if DB does not exist
if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + "\n" + row["Review"],
            metadata={
                "rating": row["Rating"],
                "date": row["Date"]
            },
        )

        documents.append(document)
        ids.append(str(i))

# Create / Load Chroma DB
vectorstore = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)

# Add documents if new DB
if add_documents:
    vectorstore.add_documents(documents=documents, ids=ids)
    vectorstore.persist()

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})