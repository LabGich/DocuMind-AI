"""Document library interface."""

from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIClientError


def render_document_library(api_client: APIClient) -> None:
    """Display uploaded documents and their metadata."""

    st.title("My documents")

    st.caption("View and manage documents uploaded to DocuMind AI.")

    try:
        result = api_client.list_documents()

    except APIClientError as exc:
        st.error(f"Could not retrieve documents: {exc}")
        return

    documents: list[dict[str, Any]] = result.get(
        "documents",
        [],
    )

    document_count = result.get("count", len(documents))

    st.metric(
        label="Uploaded documents",
        value=document_count,
    )

    st.divider()

    if not documents:
        st.info("You haven't uploaded any documents yet. Upload a PDF to get started.")
        return

    for document in documents:
        with st.container(border=True):
            col1, col2 = st.columns([4, 1])

            with col1:
                st.subheader(document["filename"])

                st.caption(
                    f"{document['page_count']} pages · {document['chunk_count']} chunks"
                )

                st.caption(f"Document ID: {document['document_id']}")

                st.caption(f"Uploaded: {document['created_at']}")

            with col2:
                st.write("")

                if st.button(
                    "View details",
                    key=f"details_{document['document_id']}",
                    use_container_width=True,
                ):
                    st.session_state.selected_document_id = document["document_id"]

            selected_document_id = st.session_state.get("selected_document_id")

            if selected_document_id == document["document_id"]:
                render_document_details(
                    api_client,
                    document["document_id"],
                )


def render_document_details(
    api_client: APIClient,
    document_id: str,
) -> None:
    """Display detailed metadata for a selected document."""

    try:
        document = api_client.get_document(document_id)

    except APIClientError as exc:
        st.error(f"Could not retrieve document details: {exc}")
        return

    with st.expander("Document details", expanded=True):
        st.write(f"**Filename:** {document['filename']}")
        st.write(f"**Pages:** {document['page_count']}")
        st.write(f"**Chunks:** {document['chunk_count']}")
        st.write(f"**Chunk size:** {document['chunk_size']}")
        st.write(f"**Overlap:** {document['overlap']}")
        st.write(f"**Created:** {document['created_at']}")
