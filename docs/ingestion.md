
# Data Ingestion — Document Loading

## 1. Overview

Data ingestion prepares data from different sources for use in a RAG system.

### RAG Ingestion Pipeline

```text
Data Sources
     ↓
Document Loading  ← This guide
     ↓
Text Splitting
     ↓
Embedding
     ↓
Vector Store
```

A document loader turns source data into LangChain Document objects.

## 2. Choosing a Document Loader

`langchain-community` package was sunset in May 2026
and is no longer actively maintained.

This project uses standalone integration packages.

Choose an integration that fits the source you want to load.

| Integration | Use Case |
|---|---|
| Unstructured | Documents and web pages |
| Docling | Complex documents and layouts |
| Firecrawl | Web scraping and crawling |
| Custom Loader | Simple files and structured data |

Reference:
https://docs.langchain.com/oss/python/integrations/document_loaders

## 3. Why Unstructured?

This project uses Unstructured to read different source formats with one loader.

Unstructured can process the following sources with the required dependencies.

- TXT
- PDF
- Word
- Markdown
- HTML
- Web pages
- PowerPoint
- Images

Other loaders may suit different source types or project requirements. For this lab, start with a plain text file.

## 4. Installation

Run `uv sync` to install the lab’s existing dependencies. The examples below show which packages to add in a new project or when enabling more file formats.

### Basic local installation

```bash
uv add langchain-unstructured unstructured
```

### Additional document formats

```bash
uv add "unstructured[docx,md,pdf]"
```

### Full local installation (Optional)

```bash
uv add "langchain-unstructured[local]"
```

Note:

- The full local installation includes many dependencies.
- PDF processing dependencies can take longer to install.
- Install the optional dependencies for the formats you need.
- Local processing works without an Unstructured API key.

## 5. How Unstructured Works

```text
Raw File
    ↓
UnstructuredLoader
    ↓
Partitioning
    ├── Title
    ├── NarrativeText
    ├── ListItem
    └── Table
    ↓
LangChain Documents
    ├── page_content
    └── metadata
```

Partitioning breaks a document into elements such as headings, paragraphs, and tables.

## 6. Basic Usage

### Load a local file

```python
from langchain_unstructured import UnstructuredLoader

loader = UnstructuredLoader("sample.txt")

documents = loader.load()
```

### Load multiple files

```python
loader = UnstructuredLoader(
    ["sample.txt", "report.pdf"]
)

documents = loader.load()
```

### Load a web page

```python
loader = UnstructuredLoader(
    web_url="https://example.com"
)

documents = loader.load()
```

## 7. Loader Output

The loader returns LangChain Document objects.

```python
Document(
    page_content="Extracted text...",
    metadata={
        "source": "sample.txt",
        "category": "NarrativeText"
    }
)
```

- `page_content`: Actual extracted text.
- `metadata`: Information about the original source.

### Inspect the output

```python
print(len(documents))
print(documents[0].page_content)
print(documents[0].metadata)
```

## 8. Loader Configuration Used in This Project

```python
loader = UnstructuredLoader(
    "sample.txt",
    chunking_strategy="basic",
    max_characters=1000000,
    include_orig_elements=False,
)

documents = loader.load()
```

### Parameters

| Parameter | Purpose |
|---|---|
| chunking_strategy | Combine extracted elements |
| max_characters | Maximum characters per combined chunk |
| include_orig_elements | Preserve original elements in metadata |

The `basic` strategy groups extracted elements into chunks within the character limit.

`max_characters=1000000` lets the loader group elements into larger documents. The loader can still return more than one document.

`include_orig_elements=False` keeps the extracted text and leaves the original element details out of the metadata.

### Why this configuration?

Unstructured groups the extracted elements. This project then uses a separate text splitter to control the size of the chunks that go into the vector store.

```text
UnstructuredLoader
    ↓
Large Document(s)
    ↓
RecursiveCharacterTextSplitter
    ↓
Small Chunks
```

## 9. Common Problems

### Problem 1: Installation takes too long

Cause:

`langchain-unstructured[local]` installs many additional
dependencies, including document processing and ML libraries.

Solution:

Install only the required packages.

```bash
uv add langchain-unstructured unstructured
```

### Problem 2: Unstructured package not found

Error:

```text
ImportError: unstructured package not found
```

Cause:

`langchain-unstructured` is the integration package.
`unstructured` is the local processing engine.

Installing the integration alone is not sufficient
for local document processing.

Solution:

```bash
uv add unstructured
```

### Problem 3: Unstructured promotional notice

```text
Thank you for using Unstructured Open Source!
```

This is a promotional notice, not an error.

Add the following to `.env`:

```env
UNSTRUCTURED_DISABLE_NOTICE=1
```

Load environment variables before using the loader:

```python
from dotenv import load_dotenv

load_dotenv()
```

### Problem 4: Installation interrupted with Ctrl+C

Check pyproject.toml and run:

```bash
uv sync
```

If the dependency was not added, rerun the original
`uv add` command.

## 10. Important Notes

- Loading does not require an embedding model.
- Loading and splitting are separate responsibilities.
- Preserve useful source metadata for later retrieval.
- Scanned PDFs may require OCR and system dependencies.
- For arbitrary JSON records, Python's built-in `json`
  module may be more suitable.
- Simple text extraction may not require Unstructured.
- During ingestion, the Gemini API is used for document embeddings.

## 11. References

- [LangChain Document Loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [LangChain Unstructured Integration](https://docs.langchain.com/oss/python/integrations/document_loaders/unstructured_file)
- [Unstructured Partitioning](https://docs.unstructured.io/open-source/core-functionality/partitioning)
- [Unstructured Chunking](https://docs.unstructured.io/open-source/core-functionality/chunking)

## 12. From Chunks to the Vector Store

- `RecursiveCharacterTextSplitter` splits the loaded text into chunks of up to 2,000 characters, with up to 200 characters of overlap.
- `build_vector_store()` embeds those chunks with the embedding client attached to the `InMemoryVectorStore`. The terminal and browser supply their session stores. The standalone demos use the default store configured through environment settings.
- `ingest_if_new()` checks the SHA-256 hash of the file contents before calling `build_vector_store()`. An identical copy is skipped even if it has a different name. The hash is saved after ingestion succeeds.

The store and the file hashes are kept in memory while the Python process is running.

## Next Stage

[Retrieval](./retrieval.md) shows how a question is matched with the chunks in the store.
