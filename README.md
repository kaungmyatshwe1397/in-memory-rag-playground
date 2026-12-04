# In-Memory RAG Playground

A local Python playground for developers testing retrieval-augmented generation (RAG). Connect chat and embedding providers, index a text file, and ask questions from the terminal or Streamlit.

[Local developer setup](docs/local-setup.md) covers cloning, installing dependencies, configuring providers, and running each entry point.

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

### Configure the standalone demos

The standalone scripts read provider settings from your shell environment or an ignored `.env` file. With only `GOOGLE_API_KEY` set, both roles use Gemini. [Configure and run the standalone demos](docs/local-setup.md#configure-the-standalone-demos).

## Supported providers

| Provider | Chat | Embeddings | Standalone credential settings |
| --- | --- | --- | --- |
| 🔵 `Google GenAI` | ✓ | ✓ | `GOOGLE_API_KEY` |
| ⚪ `OpenAI` | ✓ | ✓ | `OPENAI_API_KEY` |
| 🟠 `Anthropic` | ✓ | — | `ANTHROPIC_API_KEY` |
| 🟡 `AWS Bedrock` | ✓ | ✓ | `AWS_BEARER_TOKEN_BEDROCK`, `AWS_REGION` |

Anthropic chat can be paired with any supported embedding provider. Model IDs are entered manually, and availability depends on your provider account and, for Bedrock, your region.

## Run the browser demo

```bash
uv run --with streamlit streamlit run web_app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. Choose your chat and embedding providers, enter the keys and model IDs, and click **Start session**. If both roles use the same provider, enter one key. Upload a text file, click **Ingest file**, then enter a question and click **Get answer**.

Each browser session has its own in-memory index. To change models, click **End session** and start a new one. Ending the session clears the index and answer, so upload your documents again.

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

## How the playground works

Use the playground to test whether a document can answer questions your users might ask. For example, upload a support policy and ask how long customers have to return an item. The app splits the policy into chunks and sends them to your embedding provider to build a searchable index. When you ask a question, it uses the same embedding model to find relevant chunks. The chat provider receives the question and those chunks to generate an answer.

The index lives in memory for the current run or browser session. In Streamlit, ending a session clears the index so you can start with a different embedding model and upload your documents again.

## Document types

| Format | How to test |
| --- | --- |
| Plain text (`.txt`) | Save a few paragraphs in `sample.txt` for the terminal and standalone demos, or upload a `.txt` file in Streamlit. Ask one question the file answers and one it leaves open. |

## Documentation

- [Ingestion](docs/ingestion.md) covers document loading and how the lab adds files to the index.
- [Retrieval](docs/retrieval.md) covers query embeddings, chunk selection, and answer generation.
- [Retriever search settings](docs/langchain_vector_retriver_method.md) explains similarity search, score thresholds, and MMR.

## License

This project is licensed under the [MIT License](LICENSE).
