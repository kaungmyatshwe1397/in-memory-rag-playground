import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter

load_dotenv()
file_path = 'sample.txt'
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = InMemoryVectorStore(embeddings)

def document_loader(file_path)->str:
    loader = UnstructuredLoader(
        "sample.txt",
        chunking_strategy="basic",
        max_characters=1000000,
        include_orig_elements=False,
    )
    document = loader.load()
    return document

def text_splitter(document)->str:
     text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=200)
     text_chunks = text_splitter.split_documents(document)
     print(f"created {len(text_chunks)} text chunks.")
     return text_chunks



def build_vector_store(file_path) -> InMemoryVectorStore:
    print("Initiating local vector store ...")

    print ("data loading ....")
    document = document_loader(file_path)

    print("splitting .....")
    text_chunks = text_splitter(document)
    
    print("Embedding and storing chunks ...")
    vector_data = vector_store.add_documents(documents=text_chunks)
    print(f"Stored {len(vector_data)} documents successfully.")

    return vector_store






if __name__ == '__main__':
    store = build_vector_store(file_path)
    print(f"Total records: {len(store.store)}")

    for record in store.store.values():
        print("ID:", record["id"])
        print("Dimensions:", len(record["vector"]))
        print("Text length:", len(record["text"]))
        print("Text preview:", record["text"][:100])
        print("Source:", record["metadata"]["source"])
        print("-" * 40)
