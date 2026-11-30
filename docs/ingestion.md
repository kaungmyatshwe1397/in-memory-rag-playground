
# Data Ingestion — Document Loading

## 1. Overview

Data ingestion ဆိုတာ source အမျိုးမျိုးက data တွေကို
RAG system မှာ အသုံးပြုနိုင်အောင် ပြင်ဆင်ပေးတဲ့ process ဖြစ်တယ်။

### RAG Ingestion Pipeline

```text
Data Sources
     ↓
Document Loading  ← Current Stage
     ↓
Text Splitting
     ↓
Embedding
     ↓
Vector Store
```

Document Loader ရဲ့ အဓိကတာဝန်က source data တွေကို
LangChain Document objects အဖြစ် ပြောင်းပေးဖို့ဖြစ်တယ်။

## 2. Choosing a Document Loader

`langchain-community` package was sunset in May 2026
and is no longer actively maintained.

ဒါကြောင့် standalone integration packages တွေကို အသုံးပြုမယ်။

Document Loader ရွေးချယ်ရာမှာ data source ပေါ်မူတည်ပြီး
သင့်တော်တဲ့ integration ကို ရွေးချယ်နိုင်တယ်။

| Integration | Use Case |
|---|---|
| Unstructured | Documents and web pages |
| Docling | Complex documents and layouts |
| Firecrawl | Web scraping and crawling |
| Custom Loader | Simple files and structured data |

Reference:
https://docs.langchain.com/oss/python/integrations/document_loaders

## 3. Why Unstructured?

ဒီ project မှာ file format အမျိုးမျိုးကို loader တစ်ခုတည်းနဲ့
ဖတ်နိုင်ဖို့ Unstructured ကို ရွေးချယ်ထားတယ်။

Supported sources include:

- TXT
- PDF
- Word
- Markdown
- HTML
- Web pages
- PowerPoint
- Images

Unstructured က တစ်ခုတည်းသော ရွေးချယ်စရာမဟုတ်ပါဘူး။
Project requirements ပေါ်မူတည်ပြီး အခြား loader တွေကိုလည်း
အသုံးပြုနိုင်တယ်။

## 4. Installation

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

- Full local installation မှာ dependencies များစွာပါဝင်တယ်။
- PDF processing dependencies တွေက installation ကြာနိုင်တယ်။
- လိုအပ်တဲ့ file formats အတွက်သာ install လုပ်သင့်တယ်။
- Local processing အတွက် Unstructured API key မလိုပါ။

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

Partitioning ဆိုတာ document တစ်ခုထဲက content တွေကို
heading, paragraph, table စတဲ့ elements တွေအဖြစ်
ခွဲခြားထုတ်ယူခြင်းဖြစ်တယ်။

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

All loaders return LangChain Document objects.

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

`basic` strategy က extracted elements တွေကို
သတ်မှတ်ထားတဲ့ character limit အတွင်း ပေါင်းပေးတယ်။

`max_characters=1000000` သတ်မှတ်ထားခြင်းက
elements တွေကို ကြီးမားတဲ့ Document အဖြစ် ပေါင်းယူဖို့ဖြစ်တယ်။
Document တစ်ခုတည်းရမယ်လို့တော့ အာမမခံနိုင်ပါဘူး။

`include_orig_elements=False` က မူလ elements တွေရဲ့
အသေးစိတ်အချက်အလက်တွေကို metadata ထဲမှာ ထပ်မသိမ်းတာဖြစ်တယ်။
Extracted text ကို ဖျက်ပစ်တာမဟုတ်ပါဘူး။

### Why this configuration?

Unstructured မှာ built-in chunking ပါဝင်ပေမဲ့
ဒီ project မှာ loading နဲ့ splitting ကို
သီးခြားစီ ထိန်းချုပ်ချင်လို့ဖြစ်တယ်။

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
- Gemini API is only required at the embedding stage
  in this project.

## 11. References

- [LangChain Document Loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [LangChain Unstructured Integration](https://docs.langchain.com/oss/python/integrations/document_loaders/unstructured_file)
- [Unstructured Partitioning](https://docs.unstructured.io/open-source/core-functionality/partitioning)
- [Unstructured Chunking](https://docs.unstructured.io/open-source/core-functionality/chunking)

## Next Stage

[Text Splitting](./splitting.md)
