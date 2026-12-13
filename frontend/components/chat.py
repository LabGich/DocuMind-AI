"""Conversational question-answering interface."""

from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIClientError


def _get_document_names(api_client: APIClient) -> dict[str, str]:
    """Return a mapping of document IDs to filenames."""

    try:
        result = api_client.list_documents()
    except APIClientError as exc:
        st.error(f"Could not retrieve the document library: {exc}")
        return {}

    return {
        document["document_id"]: document["filename"]
        for document in result.get("documents", [])
    }


def _render_sources(
    sources: list[dict[str, Any]],
    document_names: dict[str, str],
) -> None:
    """Display evidence references associated with an answer."""

    if not sources:
        st.caption("No source references were returned.")
        return

    with st.expander(f"View evidence ({len(sources)} sources)"):
        for index, source in enumerate(sources, start=1):
            document_id = source["document_id"]
            filename = document_names.get(
                document_id,
                "Unknown document",
            )

            st.markdown(
                f"**Source {index}: {filename} — Page {source['page_number']}**"
            )

            st.caption(f"Chunk ID: {source['chunk_id']}")
            st.write(source["excerpt"])

            if index < len(sources):
                st.divider()


def _render_message(
    message: dict[str, Any],
    document_names: dict[str, str],
) -> None:
    """Render an individual conversation message."""

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if message.get("insufficient_information"):
                st.info(
                    "This answer is based on insufficient evidence "
                    "in the selected documents."
                )

            sources = message.get("sources", [])

            _render_sources(
                sources,
                document_names,
            )


def render_chat_interface(api_client: APIClient) -> None:
    """Render the conversational document question-answering interface."""

    st.title("Ask your documents")

    st.caption("Ask questions and receive answers grounded in your uploaded documents.")

    documents = _get_document_names(api_client)

    if not documents:
        st.info(
            "Upload a PDF and index it before asking questions. "
            "You can do this from My documents."
        )
        return

    # ensure each selector option maps to exactly one document
    document_options = {
        "All documents": None,
    }

    for document_id, filename in documents.items():
        label = f"{filename} ({document_id[:8]})"
        document_options[label] = document_id

    selected_filename = st.selectbox(
        "Search scope",
        options=list(document_options),
        help=(
            "Choose one document or search across all uploaded documents. "
            "Only indexed documents can provide searchable evidence."
        ),
    )

    selected_document_id = document_options[selected_filename]

    col1, col2 = st.columns([3, 1])

    with col1:
        n_results = st.slider(
            "Evidence chunks to retrieve",
            min_value=1,
            max_value=20,
            value=5,
            help="Controls how many relevant document chunks are retrieved.",
        )

    with col2:
        st.write("")
        st.write("")
        if st.button(
            "Clear conversation",
            use_container_width=True,
        ):
            st.session_state.documind_messages = []
            st.rerun()

    if "documind_messages" not in st.session_state:
        st.session_state.documind_messages = []

    # Display previous messages.
    for message in st.session_state.documind_messages:
        _render_message(
            message,
            documents,
        )

    question = st.chat_input("Ask a question about your documents...")

    if not question:
        return

    # Display and store the user's question.
    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.documind_messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(question)

    # Submit the question to the existing RAG API.
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            try:
                result = api_client.ask_question(
                    question=question,
                    n_results=n_results,
                    document_id=selected_document_id,
                )

                # temp diagnostics
                print("\n========== DOCUMIND DEBUG ==========")
                print(f"Backend URL: {api_client.base_url}")
                print(f"Question: {question}")
                print(f"Requested results: {n_results}")
                print(f"Selected document: {selected_document_id}")
                print(f"Returned answer: {result.get('answer')}")
                print(f"Number of sources: {len(result.get('sources', []))}")
                print(
                    "Returned chunk IDs:",
                    [source["chunk_id"] for source in result.get("sources", [])],
                )
                print("====================================\n")
                ##

                answer = result["answer"]
                sources = result.get("sources", [])
                insufficient_information = result.get(
                    "insufficient_information",
                    False,
                )

                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "insufficient_information": insufficient_information,
                }

                st.markdown(answer)

                if insufficient_information:
                    st.info(
                        "The documents did not contain sufficient "
                        "evidence to answer this question."
                    )

                _render_sources(
                    sources,
                    documents,
                )

                st.session_state.documind_messages.append(assistant_message)

            except APIClientError as exc:
                st.error(f"Could not generate an answer: {exc}")
