# DocuMind AI

An AI-powered document intelligence assistant that uses
Retrieval-Augmented Generation (RAG) to answer questions
grounded in uploaded documents.

## Technology Stack

- Python 3.12
- FastAPI
- Streamlit
- Google Gemini API
- OpenAI-compatible Python SDK
- ChromaDB
- PyMuPDF
- uv

## AI Configuration

DocuMind AI currently uses Google's Gemini API through
the OpenAI-compatible Python SDK.

The model is configurable through the GEMINI_MODEL
environment variable.

## Setup

1. Install dependencies:

   uv sync

2. Create a `.env` file using `.env.example` as a template.

3. Add your Gemini API key and model.

4. Run the backend:

   uv run uvicorn backend.main:app --reload

5. Run the tests:

   uv run pytest -v