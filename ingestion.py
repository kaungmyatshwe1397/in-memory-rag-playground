from functools import cache
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from hashlib import file_digest
from pathlib import Path
from threading import Lock


ingested_file_hashes: set[str] = set()
ingest_lock = Lock()


file_path = 'sample.txt'
@cache
def get_vector_store() -> InMemoryVectorStore:
    load_dotenv()
    return InMemoryVectorStore(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    )


def document_loader(file_path:str)->list[Document]:
    loader = UnstructuredLoader(
        file_path=file_path,
        chunking_strategy="basic",
        max_characters=1000000,
        include_orig_elements=False,
    )
    document = loader.load()
    return document

def text_splitter(document:list[Document])->list[Document]:
     text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000,chunk_overlap=200)
     text_chunks = text_splitter.split_documents(document)
     print(f"created {len(text_chunks)} text chunks.")
     return text_chunks


def build_vector_store(
    file_path: str | Path, store: InMemoryVectorStore | None = None
) -> InMemoryVectorStore:
    if store is None:
        store = get_vector_store()
    print("Initiating local vector store ...")

    print ("data loading ....")
    document = document_loader(file_path)

    print("splitting .....")
    text_chunks = text_splitter(document)
    
    print("Embedding and storing chunks ...")
    vector_data = store.add_documents(documents=text_chunks)
    print(f"Stored {len(vector_data)} documents successfully.")

    return store

def ingest_if_new(file_path: str | Path) -> bool:
    """Call build_vector_store only for file content we haven't seen."""
    path = Path(file_path)
    with path.open("rb") as source:
        file_hash = file_digest(source, "sha256").hexdigest()

    # Keep the duplicate check and hash update together.
    with ingest_lock:
        if file_hash in ingested_file_hashes:
            print(f'{file_path} is already embedded.')
            return False

        build_vector_store(str(path))
        ingested_file_hashes.add(file_hash)
        print(f"Ingestion for : {file_path} is success.")
        print(f"Total records: {len(get_vector_store().store)}")
        return True    






if __name__ == '__main__':

    print(ingest_if_new(file_path))  # True
    print(ingest_if_new(file_path))  # False
    store = get_vector_store()

    for record in store.store.values():
        print("ID:", record["id"])
        print("Dimensions:", len(record["vector"]))
        print("Text length:", len(record["text"]))
        print("Text preview:", record["text"][:100])
        print("Source:", record["metadata"]["source"])
        print("-" * 40)
