"""Sidebar navigation and backend status."""

import streamlit as st

from frontend.api_client import APIClient, APIClientError


def render_sidebar(api_client: APIClient) -> str:
    """Render application navigation and return selected page."""

    with st.sidebar:
        st.title("DocuMind AI")
        st.caption("Intelligent document assistant")

        st.divider()

        page = st.radio(
            "Navigation",
            options=["Ask documents", "My documents"],
            index=0,
            label_visibility="collapsed",
        )

        st.divider()

        st.subheader("Backend status")

        try:
            health = api_client.health_check()

            if health.get("status") == "healthy":
                st.success("Backend connected")
            else:
                st.warning("Backend status unknown")

        except APIClientError:
            st.error("Backend unavailable")

        st.divider()

        st.caption("DocuMind AI · Version 0.1.0")

    return page
