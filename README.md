# In-Memory RAG Playground

A small Python project for learning retrieval-augmented generation (RAG). Index a text file, ask a question about it, and see how the retrieved text reaches the model. Try the pipeline from the terminal or use the local Streamlit UI.

```text
File → load → split → embed → in-memory vector store
Question → embed → retrieve relevant chunks → prompt → Gemini answer
```

## Quick start

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a [Gemini API key](https://ai.google.dev/gemini-api/docs/api-key).

From the project root, install the project dependencies.

```bash
uv sync
```

Create a `.env` file in the project root and set your API key.

```dotenv
GOOGLE_API_KEY=replace_with_your_key
```

The repository ignores `.env`. Keep your key there or set it in your environment.

### Try it from the terminal

Create a `sample.txt` file in the project root with a few paragraphs of any text you want to query. The sample file is ignored by Git.

```bash
uv run main.py
```

The script indexes `sample.txt`, asks “What is this document about?”, and prints the answer in Burmese.

### Try it in the browser

```bash
uv run --no-sync --with streamlit streamlit run web_app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. Choose a text file, click **Ingest file**, then enter a question and click **Get answer**. The page shows the latest answer. You can index another file while the app is running.

#### Browser demo

![Streamlit page showing an uploaded text file and two indexed chunks](docs/screenshots/browser-ingestion.png)

<details>
<summary>See the sample file and two example answers</summary>

**Sample input**

![Plain text document used in the demo](docs/screenshots/sample-file.png)

**The answer is in the document**

![The app answers the name question in Burmese using the uploaded document](docs/screenshots/answer-from-document.png)

**The document has no answer**

![The app says the document does not state a favorite drink](docs/screenshots/answer-missing-context.png)

</details>

## Test each step

| Command | What it shows |
| --- | --- |
| `uv run ingestion.py` | Indexes `sample.txt`, tries it again to show duplicate detection, and prints the stored chunks. |
| `uv run retrevial.py` | Indexes the sample in the current process, then uses the retrieval chain to answer a question. |
| `uv run main.py` | Runs the complete pipeline from a single entry point. |

## Project scope

- The vector store and the file hashes live in Python memory. Each process starts with an empty store. Closing the terminal process or stopping the web app clears its index.
- The project uses Gemini for document and question embeddings and for answer generation. Document text and questions are sent to the Gemini API during those steps.
- Start with a plain text file. Other formats depend on the loader and its optional dependencies.

## Documentation

- [Ingestion](docs/ingestion.md) covers document loading and how the lab adds files to the index.
- [Retrieval](docs/retrieval.md) covers query embeddings, chunk selection, and answer generation.
- [Retriever search settings](docs/langchain_vector_retriver_method.md) explains similarity search, score thresholds, and MMR.

## License

This project is licensed under the [MIT License](LICENSE).
