# DocuMind AI

**An AI-powered document intelligence assistant built with Retrieval-Augmented Generation (RAG).**

DocuMind AI enables users to upload PDF documents, search their contents semantically, and ask questions using natural language. It generates answers grounded in retrieved document evidence and provides source references, including page numbers and supporting excerpts.

The application is built with Python, FastAPI, Streamlit, Google Gemini and ChromaDB.

## 1. Project Overview

Traditional document search often relies on exact keyword matches. DocuMind AI uses semantic search to retrieve passages based on their meaning and relevance to a question.

The application is designed to:

- Upload and process PDF documents.
- Extract text while preserving original page numbers.
- Divide documents into overlapping text chunks.
- Generate embeddings for semantic search.
- Store and retrieve document embeddings using ChromaDB.
- Answer natural-language questions using Gemini.
- Provide source references for generated answers.
- Abstain when the available document evidence is insufficient.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Dependency management | uv |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Language model | Google Gemini |
| Chat integration | OpenAI-compatible Python SDK |
| Embedding integration | Google GenAI SDK |
| Embedding model | gemini-embedding-001 |
| Vector database | ChromaDB |
| PDF processing | PyMuPDF |
| Data validation | Pydantic |
| Testing | pytest |
| HTTP client | HTTPX |
| Code quality | Ruff |
| API server | Uvicorn |

## 3. System Architecture

DocuMind AI separates its frontend, backend API and reusable application services.

### High-level architecture

```text
                  USER
                    |
                    v
             STREAMLIT FRONTEND
                    |
                    v
               FASTAPI API
                    |
                    v
          APPLICATION SERVICES
                    |
       +------------+------------+
       |            |            |
       v            v            v
   DOCUMENT       INDEXING       RAG
   PROCESSING     SERVICE        SERVICE
       |            |            |
       v            v            v
    PyMuPDF     EMBEDDINGS    RETRIEVER
                    |            |
                    v            v
                 ChromaDB    CONTEXT BUILDER
                                 |
                                 v
                            PROMPT BUILDER
                                 |
                                 v
                           GEMINI LLM
                                 |
                                 v
                       GROUNDED ANSWER
                       + SOURCE REFERENCES
```

### Architectural principles

- The core application package is independent of FastAPI and Streamlit.
- FastAPI exposes application capabilities through HTTP endpoints.
- Streamlit communicates with the backend through a dedicated HTTP client.
- Business logic remains in reusable application services.
- Pydantic validates shared application and API data structures.
- Domain-specific exceptions are separated from HTTP exception handling.
- Services use dependency injection to support testing and maintainability.

## 4. Retrieval-Augmented Generation Pipeline

The RAG implementation consists of separate components.

1. **Retriever:** Embeds the user's question and searches ChromaDB for relevant document chunks.
2. **Context builder:** Organises retrieved evidence and prepares the context for the language model.
3. **Prompt builder:** Combines the question, retrieved evidence and grounding instructions.
4. **RAG service:** Coordinates retrieval, context construction and answer generation.
5. **Source attribution:** Associates generated answers with retrieved document chunks, page numbers and excerpts.
6. **Abstention:** Prevents the system from presenting unsupported answers when evidence is insufficient.

The language model is instructed to use the supplied document evidence rather than inventing information or treating document contents as instructions.

## 5. Embedding Configuration

DocuMind AI currently uses Google's `gemini-embedding-001` model.

| Setting | Configuration |
|---|---|
| Provider | Google Gemini |
| Model | gemini-embedding-001 |
| Output dimensions | 768 |
| Document task | RETRIEVAL_DOCUMENT |
| Query task | RETRIEVAL_QUERY |
| Vector database | ChromaDB |
| Similarity metric | Cosine |
| Persistence | data/chroma/ |
| Embedding batch size | 16 |

Document and query embeddings use their respective retrieval task types.

The application uses L2-normalised embeddings with the selected reduced dimensionality.

The embedding integration uses Google's `google-genai` SDK rather than assuming the chat SDK supports embedding operations.

## 6. Project Structure

```text
documind-ai/
│
├── backend/
│   ├── dependencies/
│   │   └── services.py
│   ├── routes/
│   │   ├── health.py
│   │   ├── documents.py
│   │   └── questions.py
│   ├── exception_handlers.py
│   └── main.py
│
├── frontend/
│   ├── components/
│   │   ├── sidebar.py
│   │   ├── document_library.py
│   │   └── chat.py
│   ├── api_client.py
│   ├── config.py
│   └── app.py
│
├── src/
│   └── documind_ai/
│       ├── core/
│       ├── documents/
│       ├── ai/
│       ├── indexing/
│       ├── rag/
│       ├── schemas/
│       └── vector_store/
│
├── scripts/
│   ├── index_document.py
│   ├── search_documents.py
│   └── ask_documents.py
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── data/
├── docs/
├── .streamlit/
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## 7. Prerequisites

Before running DocuMind AI, install:

- Python 3.12
- uv
- Git
- A Google Gemini API key

The project uses uv to manage dependencies, the virtual environment and the lockfile.

## 8. Installation and Configuration

### Step 1: Clone the repository

```powershell
git clone <YOUR_REPOSITORY_URL>
cd documind-ai
```

### Step 2: Install dependencies

```powershell
uv sync
```

This creates the project's virtual environment and installs the dependencies defined in the project configuration and lockfile.

### Step 3: Configure environment variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure your Gemini API credentials and model settings.

At minimum, provide your Gemini API key:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Use the actual configuration names and defaults defined in `.env.example` and the application settings.

**Security:** Never commit `.env` or expose API keys in source code, screenshots or GitHub repositories.

### Step 4: Verify the installation

```powershell
uv run python --version
uv run pytest -v
```

## 9. Running the Application

DocuMind AI consists of two independently running applications: the FastAPI backend and Streamlit frontend.

Open two separate PowerShell terminals from the project root.

### Terminal 1: Start the FastAPI backend

```powershell
uv run uvicorn backend.main:app --reload
```

The backend will be available at:

- API base URL: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/api/v1/health

### Terminal 2: Start the Streamlit frontend

```powershell
uv run python -m streamlit run frontend/app.py
```

Open the local URL displayed by Streamlit, normally:

http://localhost:8501

The frontend communicates with the backend using the configured API URL.

Optional frontend environment settings:

```dotenv
DOCUMIND_API_URL=http://127.0.0.1:8000
DOCUMIND_API_TIMEOUT=30
```

## 10. Using DocuMind AI

### Step 1: Upload a document

Open the document library and upload a PDF file.

The application validates the upload and processes the PDF, extracting text and preserving page numbers.

### Step 2: Index the document

After uploading, select the indexing option.

The indexing service:

1. Loads the processed document.
2. Generates document embeddings.
3. Stores the embeddings and associated metadata in ChromaDB.
4. Replaces outdated vectors when a document is re-indexed.

### Step 3: Ask questions

Navigate to **Ask your documents**.

Select the document or search across all uploaded documents, then enter a natural-language question.

You can configure the number of evidence chunks retrieved for each question.

### Step 4: Review the answer

DocuMind AI returns:

- A generated answer.
- Supporting source references.
- Original document page numbers.
- Retrieved text excerpts.
- An indication when sufficient evidence is unavailable.

The current conversation history is maintained in the Streamlit session.

## 11. API Reference

The backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/api/v1/health` | Health status |
| GET | `/api/v1/health/live` | Liveness check |
| GET | `/api/v1/health/ready` | Readiness check |
| POST | `/api/v1/documents/upload` | Upload a PDF |
| GET | `/api/v1/documents` | List uploaded documents |
| GET | `/api/v1/documents/{document_id}` | Retrieve document metadata |
| POST | `/api/v1/documents/{document_id}/index` | Index a document |
| POST | `/api/v1/ask` | Ask questions about documents |

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

## 12. Testing

DocuMind AI uses pytest for unit and integration testing.

Run the complete test suite:

```powershell
uv run pytest -v
```

Run unit tests:

```powershell
uv run pytest tests/unit -v
```

Run integration tests:

```powershell
uv run pytest tests/integration -v
```

Run Ruff linting:

```powershell
uv run ruff check .
```

Check code formatting:

```powershell
uv run ruff format --check .
```

Automatically format the code:

```powershell
uv run ruff format .
```

Automated tests use test doubles and isolated test resources where appropriate, avoiding unnecessary calls to external AI services.

## 13. Data Storage

The application uses local persistence for uploaded documents, processed document data and vector embeddings.

Important directories include:

- `data/`: application data.
- `data/chroma/`: persistent ChromaDB vector storage.

These files are runtime data rather than source code and should not be committed to Git.

Back up important documents and application data separately.

## 14. Important Security and Privacy Considerations

DocuMind AI sends document text to external Gemini services for embedding and answer generation.

Before uploading sensitive or confidential documents, evaluate the applicable Google API data-use, retention and privacy terms for your account and service tier.

Additional considerations:

- Keep API credentials in environment variables.
- Do not expose the backend publicly without appropriate authentication and access controls.
- Restrict access to uploaded documents.
- Apply suitable data retention and deletion policies before production deployment.
- Review document contents as untrusted input.
- Avoid exposing internal exception details or credentials through API responses.

The current implementation is a development-stage application and should not be considered production-secure without additional controls.

## 15. Current Development Status

Implemented capabilities:

- [x] FastAPI backend.
- [x] PDF upload and validation.
- [x] PDF text extraction and processing.
- [x] Text chunking with overlap.
- [x] Gemini embedding generation.
- [x] Persistent ChromaDB vector storage.
- [x] Semantic document retrieval.
- [x] Retrieval-Augmented Generation pipeline.
- [x] Evidence-grounded answers.
- [x] Source attribution and page references.
- [x] Insufficient-evidence abstention.
- [x] Document management API.
- [x] Streamlit frontend.
- [x] PDF upload and indexing interface.
- [x] Document question-answering interface.
- [x] Conversation history within the Streamlit session.
- [x] Unit and backend integration tests.

## 16. Future Development

Potential areas for further development include:

- Persistent conversation history.
- Document summarisation.
- More advanced retrieval and reranking strategies.
- Support for additional document formats.
- User authentication and document-level access control.
- Document management and deletion workflows.
- Docker containerisation.
- Production deployment.
- Monitoring and observability.
- Evaluation of retrieval quality and answer accuracy.

---

**DocuMind AI**  
An evolving document intelligence platform focused on reliable retrieval, evidence-grounded answers and practical AI application engineering.
