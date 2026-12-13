# DocuMind AI

An AI-powered document intelligence assistant that uses
Retrieval-Augmented Generation (RAG) to answer questions
grounded in uploaded documents.

DocuMind AI has the ability to understand the meaning of document content and retrieve relevant passages, rather than relying on exact keyword matches.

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

## Selecting the Embedding Model

Google's current documentation identifies two relevant models:
Model	               Characteristics
gemini-embedding-001	Text embeddings, up to 3,072 dimensions
gemini-embedding-2	Newer multimodal embeddings, up to 3,072 dimensions, with a longer context window

DocuMind AI will initially use gemini-embedding-001 as a straightforward text-retrieval model. We'll keep the model configurable so we can evaluate gemini-embedding-2 later.

DocuMind AI uses Google's google-genai Python SDK for embeddings, rather than assuming the existing OpenAI-compatible chat client supports Gemini embeddings.

- Embedding -> converting texts into numerical vectors

## Understand the Embedding Design

We'll use these settings:
Setting	            Choice
Provider	            Google Gemini
Model	               gemini-embedding-001
Output               dimensions	768
Document task	      RETRIEVAL_DOCUMENT
Query task	         RETRIEVAL_QUERY
Vector database	   ChromaDB
Similarity metric	   Cosine
Persistence	         data/chroma/

Why 768 dimensions? Google's documentation recommends 768, 1536 or 3072 dimensions. A smaller vector reduces storage and computation. With gemini-embedding-001, however, reduced-dimensional vectors need L2 normalization, which is implemented in DocuMind AI.

DocuMind AI sends document texts in small batches. The google-genai SDK supports multiple text inputs for gemini-embedding-001; DocuMind AI uses batches of 16 rather than sending an unnecessarily large request.

## Understand the RAG Pipeline

1. Retriever: Finds relevant chunks using Gemini embeddings and ChromaDB.
2. Context builder: Organises retrieved evidence, optionally including neighbouring chunks.
3. Prompt builder: Constructs instructions and evidence for Gemini.
4. RAG service: Generates answers grounded in retrieved evidence.
5. Source attribution: Returns document IDs, page numbers and supporting excerpts.
6. Abstention: Tells the user when the uploaded documents don't contain sufficient evidence.

## The RAG Architecture

                  User question
                        ⬇️
                  Retriever
Embeds the question and searches ChromaDB for relevant chunks.
                        ⬇️
                  Context builder
Organises retrieved chunks, expands neighbouring context where useful 
and prepares source references.
                        ⬇️
                  Prompt builder
Combines the question, evidence and grounding instructions.
                        ⬇️
                  RAG service
Coordinates the pipeline and calls the Gemini language model.
                        ⬇️
        Grounded answer + source references

## API Endpoints

- GET /
- GET /api/v1/health
- POST /api/v1/documents/upload
- GET /api/v1/documents
- GET /api/v1/documents/{document_id}
- POST /api/v1/documents/{document_id}/index
- POST /api/v1/ask

## Setup

1. Install dependencies:

   uv sync

2. Create a `.env` file using `.env.example` as a template.

3. Add your Gemini API key and model.

4. Run the backend:

   uv run uvicorn backend.main:app --reload

5. Run the tests:

   uv run pytest -v