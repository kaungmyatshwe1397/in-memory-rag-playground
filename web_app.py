import logging
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import streamlit as st

from provider_config import ProviderConfigError
from ingestion import get_vector_store, ingest_if_new
from retrevial import data_retrieval_chain


def main() -> None:
    st.set_page_config(page_title="Local RAG Lab", page_icon="📄")
    st.title("Local RAG Lab")
    try:
        vector_store = get_vector_store()
    except ProviderConfigError as error:
        st.error(str(error))
        return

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
                    added = ingest_if_new(path)
            except Exception:
                logging.exception("Document ingestion failed")
                st.error("Could not ingest this file. Check the terminal for details.")
            else:
                if added:
                    st.session_state.pop("answer", None)
                    st.success(f"Indexed {name}.")
                else:
                    st.info(f"{name} has already been indexed.")

    st.caption(f"Chunks in memory: {len(vector_store.store)}")

    with st.form("question"):
        st.subheader("Ask a question")
        question = st.text_input("Question")
        ask = st.form_submit_button("Get answer", type="primary")

    if ask:
        st.session_state.pop("answer", None)
        question = question.strip()
        if not question:
            st.warning("Enter a question.")
        elif not vector_store.store:
            st.warning("Ingest a document first.")
        else:
            try:
                with st.spinner("Finding relevant text and generating an answer…"):
                    if "chain" not in st.session_state:
                        st.session_state["chain"] = data_retrieval_chain(vector_store)
                    st.session_state["answer"] = st.session_state["chain"].invoke(
                        {"question": question}
                    )
            except ProviderConfigError as error:
                st.error(str(error))
            except Exception:
                logging.exception("Could not answer the question")
                st.error("Could not answer the question. Check the terminal for details.")

    if "answer" in st.session_state:
        st.subheader("Answer")
        st.markdown(st.session_state["answer"])


if __name__ == "__main__":
    main()
