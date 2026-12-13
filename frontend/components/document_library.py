"""Document library, PDF upload, and document indexing interface."""

from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIClientError

MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024


def validate_pdf_upload(filename: str, content: bytes) -> str | None:
    """Validate a PDF before sending it to the backend.

    Returns an error message if validation fails, otherwise None.
    """

    if not filename.lower().endswith(".pdf"):
        return "Only PDF files are supported."

    if not content:
        return "The uploaded file is empty."

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        return "The PDF exceeds the maximum upload size of 20 MB."

    # PDF headers should appear within the first 1024 bytes.
    if b"%PDF-" not in content[:1024]:
        return "The uploaded file does not appear to be a valid PDF."

    return None


def render_upload_section(api_client: APIClient) -> None:
    """Display the PDF upload interface."""

    st.subheader("Upload a document")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        help="Maximum file size: 20 MB.",
    )

    if uploaded_file is None:
        return

    content = uploaded_file.getvalue()

    validation_error = validate_pdf_upload(
        filename=uploaded_file.name,
        content=content,
    )

    if validation_error:
        st.error(validation_error)
        return

    st.caption(
        f"Selected: {uploaded_file.name} ({len(content) / (1024 * 1024):.2f} MB)"
    )

    if st.button(
        "Upload PDF",
        type="primary",
        key="upload_pdf_button",
    ):
        try:
            with st.spinner("Uploading and processing your PDF..."):
                result = api_client.upload_document(
                    filename=uploaded_file.name,
                    content=content,
                )

            document = result["document"]

            st.success(result.get("message", "Document uploaded successfully."))

            st.write(f"**Filename:** {document['filename']}")
            st.write(f"**Pages:** {document['page_count']}")
            st.write(f"**Chunks:** {document['chunk_count']}")
            st.caption(
                "Your document has been uploaded and processed. "
                "Index it below to make its content searchable."
            )

        except APIClientError as exc:
            st.error(f"Document upload failed: {exc}")


def render_document_library(api_client: APIClient) -> None:
    """Display uploaded documents and their metadata."""

    st.title("My documents")

    st.caption("Upload, index, and manage documents in DocuMind AI.")

    render_upload_section(api_client)

    st.divider()

    st.subheader("Document library")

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
        st.info(
            "You haven't uploaded any documents yet. Upload a PDF above to get started."
        )
        return

    for document in documents:
        document_id = document["document_id"]

        with st.container(border=True):
            col1, col2, col3 = st.columns([4, 1, 1])

            with col1:
                st.subheader(document["filename"])

                st.caption(
                    f"{document['page_count']} pages · {document['chunk_count']} chunks"
                )

                st.caption(f"Document ID: {document_id}")

                st.caption(f"Uploaded: {document['created_at']}")

            with col2:
                st.write("")

                if st.button(
                    "View details",
                    key=f"details_{document_id}",
                    use_container_width=True,
                ):
                    st.session_state.selected_document_id = document_id

            with col3:
                st.write("")

                if st.button(
                    "Index document",
                    key=f"index_{document_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    index_document(api_client, document_id)

            selected_document_id = st.session_state.get("selected_document_id")

            if selected_document_id == document_id:
                render_document_details(
                    api_client,
                    document_id,
                )


def index_document(
    api_client: APIClient,
    document_id: str,
) -> None:
    """Generate embeddings and index a document."""

    try:
        with st.spinner("Generating embeddings and indexing document..."):
            result = api_client.index_document(document_id)

        st.success("Document indexed successfully.")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Document chunks",
            result["chunk_count"],
        )

        col2.metric(
            "Stored vectors",
            result["stored_count"],
        )

        col3.metric(
            "Total vectors",
            result["total_vectors"],
        )

    except APIClientError as exc:
        st.error(f"Document indexing failed: {exc}")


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
