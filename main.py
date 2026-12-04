import logging
from getpass import GetPassWarning
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langsmith import tracing_context

from ingestion import build_vector_store
from provider_setup import (
    EMBEDDING_PROVIDERS,
    EXAMPLES,
    ModelFailure,
    Selection,
    SessionEmbeddings,
    choose,
    connect,
    model_id,
    prepare_chat,
)
from retrevial import data_retrieval_chain


def run(file_path: Path) -> None:
    while True:
        provider = choose("Which API do you want to connect for chat?", list(EXAMPLES))
        connection = connect(provider)
        chat = Selection(connection, "chat", model_id(provider, "chat"))
        chat_client = prepare_chat(chat)
        chat_key = connection.key

        if provider in EMBEDDING_PROVIDERS:
            action = choose("Which API should handle embeddings?", [
                f"Reuse {provider} and its key",
                "Connect a different provider",
            ])
            embedding_connection = connection
            if action == "Connect a different provider":
                embedding_connection = connect(choose(
                    "Choose an embedding provider",
                    [name for name in EMBEDDING_PROVIDERS if name != provider],
                ))
            break

        print("Anthropic's direct API covers chat. Connect Google GenAI, OpenAI, or AWS Bedrock for embeddings.")
        print("For a single key, switch to one of those providers for both roles.")
        action = choose("How would you like to continue?", [
            "Keep Anthropic and connect an embedding provider",
            "Switch the chat provider",
        ])
        if action == "Keep Anthropic and connect an embedding provider":
            embedding_connection = connect(choose("Choose an embedding provider", EMBEDDING_PROVIDERS))
            break

    embedding = Selection(
        embedding_connection, "embedding", model_id(embedding_connection.provider, "embedding")
    )
    store = None
    indexed_with = None
    while True:
        if chat_key != connection.key:
            chat_client = prepare_chat(chat)
            chat_key = connection.key

        embedding_config = (embedding.model, embedding_connection.key)
        try:
            if indexed_with != embedding_config:
                embeddings = SessionEmbeddings(embedding, embedding.client())
                store = build_vector_store(file_path, InMemoryVectorStore(embeddings))
                indexed_with = embedding_config
            chain = data_retrieval_chain(store, chat_client)
            answer = chain.invoke({"question": "What is this document about?"})
        except ModelFailure as error:
            selection = chat if error.role == "chat" else embedding
            selection.recover(error)
            if selection is chat:
                chat_client = prepare_chat(chat)
                chat_key = connection.key
        else:
            print(answer)
            return


def main() -> None:
    file_path = Path("sample.txt")
    if not file_path.is_file():
        print("Create sample.txt in the project directory before running the playground.")
        return

    # Some SDK integrations log raw exceptions, which may contain credentials.
    previous_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with tracing_context(enabled=False):
            run(file_path)
    except GetPassWarning:
        print("Hidden input is unavailable. Run the playground in an interactive terminal.")
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")
    finally:
        logging.disable(previous_level)


if __name__ == "__main__":
    main()
