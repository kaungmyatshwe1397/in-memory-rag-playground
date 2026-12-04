from functools import cache
from langchain_unstructured import UnstructuredLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from hashlib import file_digest
from pathlib import Path
from threading import Lock

from provider_config import make_configured_client


ingested_file_hashes: set[str] = set()
ingest_lock = Lock()


file_path = 'sample.txt'
@cache
def get_vector_store() -> InMemoryVectorStore:
    """Return the shared vector store used by the standalone entry points.

    `make_configured_client("embedding")` reads `RAG_EMBEDDING_PROVIDER`
    and `RAG_EMBEDDING_MODEL` from the environment or `.env`, then passes
    the model ID and provider credentials to `provider_setup.make_client()`.

    For example, with only `GOOGLE_API_KEY` set, the helper builds the
    equivalent of::

        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=key,
            vertexai=False,
            max_retries=0,
        )

    Here `key` is the configured Google API key. The vector store uses this
    client for both document chunks and search queries. Restart the process
    after changing the provider or model so the cached store is rebuilt.
    The interactive terminal and browser pass their own stores during ingestion.
    """
    return InMemoryVectorStore(make_configured_client("embedding"))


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

def ingest_if_new(
    file_path: str | Path,
    *,
    store: InMemoryVectorStore | None = None,
    file_hashes: set[str] | None = None,
) -> bool:
    """Index new content using the default index or the caller's store and hashes."""
    if (store is None) != (file_hashes is None):
        raise ValueError("Supply the vector store and its file hashes together.")
    if file_hashes is None:
        file_hashes = ingested_file_hashes
    path = Path(file_path)
    with path.open("rb") as source:
        file_hash = file_digest(source, "sha256").hexdigest()

    # Keep the duplicate check and hash update together.
    with ingest_lock:
        if file_hash in file_hashes:
            print(f'{file_path} is already embedded.')
            return False

        store = build_vector_store(path, store)
        file_hashes.add(file_hash)
        print(f"Ingestion for : {file_path} is success.")
        print(f"Total records: {len(store.store)}")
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
