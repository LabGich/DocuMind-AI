"""Main Streamlit application."""

import streamlit as st

from frontend.api_client import APIClient
from frontend.components.document_library import (
    render_document_library,
)
from frontend.components.sidebar import render_sidebar


st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Run the DocuMind AI frontend."""

    api_client = APIClient()

    try:
        page = render_sidebar(api_client)

        if page == "My documents":
            render_document_library(api_client)

        elif page == "Ask documents":
            st.title("Ask your documents")

            st.info(
                "The document question-answering interface "
                "will be implemented in Stage 4."
            )

    finally:
        api_client.close()


if __name__ == "__main__":
    main()
