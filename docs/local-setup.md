# Local developer setup

You need Python 3.12 or newer, uv, and API keys for the providers you want to use. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

## Clone and install

```bash
git clone https://github.com/kaungmyatshwe1397/in-memory-rag-playground.git
cd in-memory-rag-playground
uv sync --locked
```

uv creates the project virtual environment and installs the dependencies recorded in `uv.lock`. Run the commands below from the repository root.

## Prepare a text file

Create `sample.txt` in the repository root. The terminal and standalone scripts read this file, and you can upload it to Streamlit.

```text
Indigo is a blue sailboat based in Phuket. Its owner uses it for weekend trips.
```

## Run the playground

| Entry point | Command | What to do |
| --- | --- | --- |
| Interactive terminal | `uv run main.py` | Choose providers, enter keys at the hidden prompts, and enter the model IDs. The script indexes `sample.txt` and asks a preset question. |
| Streamlit | `uv run --with streamlit streamlit run web_app.py --server.address 127.0.0.1` | Open the local URL, configure both model roles, and click **Start session**. Upload `sample.txt`, click **Ingest file**, and ask “What color is Indigo?” |

In Streamlit, click **End session** to clear the current index and choose different models. Upload your documents again in the new session.

## Configure the standalone demos

The standalone scripts read settings from your shell environment or an ignored `.env` file in the repository root. Keep real keys in one of those locations. The interactive terminal and Streamlit collect their settings at startup.

For a single-key Gemini setup, add this to `.env`:

```dotenv
GOOGLE_API_KEY=your-key-here
```

This uses `gemini-4-hydrogen` for chat and `gemini-embedding-001` for embeddings. Set the respective model ID explicitly to try other models. The following example uses Anthropic for chat and OpenAI for embeddings:

```dotenv
RAG_CHAT_PROVIDER=Anthropic
RAG_CHAT_MODEL=claude-sonnet-4-6
ANTHROPIC_API_KEY=your-anthropic-key-here

RAG_EMBEDDING_PROVIDER=OpenAI
RAG_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your-openai-key-here
```

Set the model ID explicitly for either role that uses a provider other than Google GenAI. For Bedrock, set `AWS_BEARER_TOKEN_BEDROCK` and `AWS_REGION` for the selected model. See the [provider table](../README.md#supported-providers) for valid provider names and credentials.

| Command | What to expect |
| --- | --- |
| `uv run ingestion.py` | Indexes `sample.txt`, tries to index it a second time to show duplicate detection, and prints chunk details. |
| `uv run retrevial.py` | Indexes `sample.txt` in the same process and answers “What is this document about?” in Burmese. |
