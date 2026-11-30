import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter

load_dotenv()



if __name__ == '__main__':
    print("Initiating local vector store ...")


    print ("data loading ....")
    loader = UnstructuredLoader(
        "sample.txt",
        chunking_strategy="basic",
        max_characters=1000000,
        include_orig_elements=False,
    )
    document = loader.load()

    print("splitting .....")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=200)
    text_chunks = text_splitter.split_documents(document)
    print(f"created {len(text_chunks)} text chunks.")


    print("Embedding and storing chunks ...")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = InMemoryVectorStore(embeddings)

    vector_data = vector_store.add_documents(documents=text_chunks)
    print(f"Stored {len(vector_data)} documents successfully.")

    print(f"Total records: {len(vector_store.store)}")

    for record in vector_store.store.values():
        print("ID:", record["id"])
        print("Dimensions:", len(record["vector"]))
        print("Text length:", len(record["text"]))
        print("Text preview:", record["text"][:100])
        print("Source:", record["metadata"]["source"])
        print("-" * 40)
