# Retrieval and Answer Generation

## 1. Overview

Retrieval finds the document chunks that are most relevant to a question. Generation uses those chunks as context for the answer.

### RAG Retrieval Pipeline

```text
Question
    ↓
Query Embedding
    ↓
Similarity Search in the Existing Vector Store
    ↓
Format the Retrieved Chunks
    ↓
Prompt with Context and Question
    ↓
Answer from the chat model
```

## 2. Use the Existing Vector Store

Ingestion puts chunks into the vector store. In this project, `data_retrieval_chain()` receives that store and creates a retriever from it.

```python
from ingestion import get_vector_store, ingest_if_new
from retrevial import data_retrieval_chain

ingest_if_new("sample.txt")
vector_store = get_vector_store()
chain = data_retrieval_chain(vector_store)

answer = chain.invoke({"question": "What is this document about?"})
print(answer)
```

Run these lines in one Python session with the demo providers configured. The terminal entry point supplies its own chat client and vector store. You can reuse the same chain after indexing another file in that session. Both operations use the same store.

## 3. What Happens to the Question?

### Step 1 — Embed the question

The retriever uses the store’s embedding model to turn the question into a vector. The terminal uses the model selected during setup. The demos use the configured embedding model, which defaults to `gemini-embedding-001`.

During retrieval, the store embeds the question and reuses the document vectors it already holds.

### Step 2 — Find the closest chunks

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
```

The default search type is similarity search. The in-memory store compares the question vector with the stored vectors using cosine similarity and returns up to three chunks. Three is a limit, and the closest chunks can still be weak matches when the document does not cover the question well.

See [Retriever search settings](langchain_vector_retriver_method.md) for other ways to select chunks.

### Step 3 — Format the context and generate an answer

`format_docs()` joins the text from the retrieved chunks with blank lines. The chain keeps the original question and adds the formatted text as `context`.

| Prompt field | What it contains |
| --- | --- |
| `question` | The original question typed by the user |
| `context` | The text of the retrieved chunks |

The chat model receives both fields. The prompt asks for a concise answer in Burmese based on the provided context. `StrOutputParser` returns the model’s answer as a string.

## 4. Inspect the Retrieved Chunks

When an answer looks off, check the chunks before changing the prompt. After you have indexed a file in the current session, run the retriever by itself.

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("What is this document about?")

for doc in docs:
    print(doc.metadata.get("source"))
    print(doc.page_content[:200])
```

This lets you see what the retriever selected before an answer is generated.

## 5. Common Problems

### The store is empty in a new run

The vector store lives in the Python process that created it. Index a file in the same process that will answer your question. The terminal entry point does both in one run, and the browser UI keeps one store while its server is running.

### `'bool' object has no attribute 'as_retriever'`

`ingest_if_new()` returns `True` when it indexes a new file and `False` when it skips a duplicate. Call it first, then pass `vector_store` to `data_retrieval_chain()`, as shown above.

## 6. References

- [LangChain InMemoryVectorStore](https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore)
- [LangChain as_retriever](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever)
- [LangChain embedding model integrations](https://docs.langchain.com/oss/python/integrations/embeddings)
