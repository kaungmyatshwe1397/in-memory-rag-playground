# In-Memory RAG Playground

A small Python project for learning retrieval-augmented generation (RAG). Index a text file, ask a question about it, and see how the retrieved text reaches the model. Connect your providers and run the pipeline from the terminal.

```text
File → load → split → embed → in-memory vector store
Question → embed → retrieve relevant chunks → prompt → answer from the chat model
```

## Quick start

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an API key for each provider you connect.

Create a `sample.txt` file in the project root with a few paragraphs you want to query, then run:

```bash
uv run main.py
```

1. Choose Google GenAI, OpenAI, Anthropic, or AWS Bedrock and enter the API key at the hidden prompt. For Bedrock, use a Bedrock bearer API key and enter its AWS region.
2. Enter a chat model ID. The displayed IDs are examples. Availability depends on the provider, account, and region.
3. Choose the embedding provider and enter an embedding model ID. Google GenAI, OpenAI, and AWS Bedrock can reuse the chat key when both roles use the same provider. Anthropic's direct API covers chat, so connect another provider for embeddings or switch chat providers to use one key.

The terminal keeps the keys in memory for that run. If a request fails, the app identifies the provider, model, and role and offers to retry, replace the key, or edit the model ID. The app tests the chat model with a short request, then indexes `sample.txt`, asks “What is this document about?”, and prints the answer in Burmese.

### Configure the browser and standalone demos

The demos read settings from the environment or the ignored `.env` file. With only `GOOGLE_API_KEY` set, they use Gemini for both roles. To choose providers and models separately, set the options below. This example uses Anthropic chat and OpenAI embeddings.

```dotenv
RAG_CHAT_PROVIDER=Anthropic
RAG_CHAT_MODEL=claude-sonnet-4-6
RAG_EMBEDDING_PROVIDER=OpenAI
RAG_EMBEDDING_MODEL=text-embedding-3-small
```

| Provider value | Roles | Credential setting |
| --- | --- | --- |
| `Google GenAI` | Chat, embeddings | `GOOGLE_API_KEY` |
| `OpenAI` | Chat, embeddings | `OPENAI_API_KEY` |
| `Anthropic` | Chat | `ANTHROPIC_API_KEY` |
| `AWS Bedrock` | Chat, embeddings | `AWS_BEARER_TOKEN_BEDROCK` and `AWS_REGION` |

For any role using a provider other than Google GenAI, set the corresponding model ID explicitly. Restart the browser server after changing settings so it creates a new in-memory index. The standalone demos read the settings on each run.

### Run the browser demo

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

The standalone ingestion and retrieval demos use the same provider configuration as the browser demo.

| Command | What it shows |
| --- | --- |
| `uv run ingestion.py` | Indexes `sample.txt`, tries it again to show duplicate detection, and prints the stored chunks. |
| `uv run retrevial.py` | Indexes the sample in the current process, then uses the retrieval chain to answer a question. |
| `uv run main.py` | Runs the complete pipeline from a single entry point. |

## Project scope

- The vector store and the file hashes live in Python memory. Each process starts with an empty store. Closing the terminal process or stopping the web app clears its index.
- The embedding provider receives document chunks and questions. The chat provider receives the question and the retrieved chunks.
- Start with a plain text file. Other formats depend on the loader and its optional dependencies.

## Documentation

- [Ingestion](docs/ingestion.md) covers document loading and how the lab adds files to the index.
- [Retrieval](docs/retrieval.md) covers query embeddings, chunk selection, and answer generation.
- [Retriever search settings](docs/langchain_vector_retriver_method.md) explains similarity search, score thresholds, and MMR.

## License

This project is licensed under the [MIT License](LICENSE).
