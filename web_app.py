from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import streamlit as st
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langsmith import tracing_context
from pydantic import SecretStr

from ingestion import ingest_if_new
from provider_setup import (
    EMBEDDING_PROVIDERS,
    EXAMPLES,
    Connection,
    ModelFailure,
    Selection,
    SessionEmbeddings,
)
from retrevial import data_retrieval_chain


def connection_fields(provider, role):
    key = st.text_input(f"{role} API key", type="password")
    region = st.text_input(f"{role} AWS region") if provider == "AWS Bedrock" else ""
    return Connection(provider, SecretStr(key.strip()), region.strip() or None)


def start_session():
    st.subheader("Set up a session")
    chat_provider = st.selectbox("Chat provider", list(EXAMPLES))
    embedding_provider = st.selectbox("Embedding provider", EMBEDDING_PROVIDERS)
    if chat_provider == "Anthropic":
        st.caption("Anthropic covers chat. Connect a separate embedding provider, or switch chat providers to use one key.")

    with st.form("setup"):
        chat_connection = connection_fields(chat_provider, "Chat")
        chat_model = st.text_input("Chat model ID", help=EXAMPLES[chat_provider]["chat"]).strip()

        if chat_provider == embedding_provider:
            st.caption(f"Embeddings will reuse the {chat_provider} key.")
            embedding_connection = chat_connection
        else:
            embedding_connection = connection_fields(embedding_provider, "Embedding")
        embedding_model = st.text_input(
            "Embedding model ID", help=EXAMPLES[embedding_provider]["embedding"]
        ).strip()
        submitted = st.form_submit_button("Start session", type="primary")

    if not submitted:
        return

    chat = Selection(chat_connection, "chat", chat_model)
    embedding = Selection(embedding_connection, "embedding", embedding_model)
    for selection in (chat, embedding):
        connection = selection.connection
        if not connection.key.get_secret_value() or not selection.model:
            st.error(f"Enter the API key and model ID for {selection.role}.")
            return
        if connection.provider == "AWS Bedrock" and not connection.region:
            st.error(f"Enter the AWS region for {selection.role}.")
            return

    try:
        with st.spinner("Checking your models…"):
            chat_client = chat.client()
            chat.call(chat_client.invoke, "Reply with OK.")
            embeddings = SessionEmbeddings(embedding, embedding.client())
            embeddings.embed_query("Connection check")
    except ModelFailure as error:
        st.error(str(error))
        return

    store = InMemoryVectorStore(embeddings)
    runnable = RunnableLambda(lambda prompt: chat.call(chat_client.invoke, prompt))
    st.session_state["rag_session"] = {
        "store": store,
        "file_hashes": set(),
        "chain": data_retrieval_chain(store, runnable),
        "chat_model": f"{chat_provider} · {chat_model}",
        "embedding_model": f"{embedding_provider} · {embedding_model}",
    }
    st.rerun()


def show_session(session):
    if st.button("End session", help="Clears this session’s documents and answer."):
        del st.session_state["rag_session"]
        st.rerun()

    st.caption(f"Chat: {session['chat_model']} | Embeddings: {session['embedding_model']}")
    vector_store = session["store"]

    with st.form("ingestion"):
        st.subheader("Add a document")
        upload = st.file_uploader("Document")
        add_file = st.form_submit_button("Ingest file")

    if add_file:
        if upload is None:
            st.warning("Choose a file to ingest.")
        else:
            # Keep the file extension so the existing loader can detect its format.
            name = PurePosixPath(upload.name.replace("\\", "/")).name
            if name in {"", ".", ".."}:
                name = "upload"

            try:
                with st.spinner("Indexing document…"), TemporaryDirectory() as folder:
                    path = Path(folder) / name
                    path.write_bytes(upload.getvalue())
                    added = ingest_if_new(path, store=vector_store, file_hashes=session["file_hashes"])
            except ModelFailure as error:
                st.error(str(error))
            except Exception:
                st.error("Could not ingest this file.")
            else:
                if added:
                    session.pop("answer", None)
                    st.success(f"Indexed {name}.")
                else:
                    st.info(f"{name} has already been indexed.")

    st.caption(f"Chunks in memory: {len(vector_store.store)}")

    with st.form("question"):
        st.subheader("Ask a question")
        question = st.text_input("Question")
        ask = st.form_submit_button("Get answer", type="primary")

    if ask:
        session.pop("answer", None)
        question = question.strip()
        if not question:
            st.warning("Enter a question.")
        elif not vector_store.store:
            st.warning("Ingest a document first.")
        else:
            try:
                with st.spinner("Finding relevant text and generating an answer…"):
                    session["answer"] = session["chain"].invoke({"question": question})
            except ModelFailure as error:
                st.error(str(error))
            except Exception:
                st.error("Could not answer the question.")

    if "answer" in session:
        st.subheader("Answer")
        st.markdown(session["answer"])


def main():
    st.set_page_config(page_title="Local RAG Lab", page_icon="📄")
    st.title("Local RAG Lab")
    with tracing_context(enabled=False):
        session = st.session_state.get("rag_session")
        if session is None:
            start_session()
        else:
            show_session(session)


if __name__ == "__main__":
    main()
