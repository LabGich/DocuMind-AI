"""Question-answering API routes."""

from fastapi import APIRouter, Depends, status

from backend.dependencies.services import get_rag_service
from documind_ai.rag.rag_service import RAGService
from documind_ai.schemas.api import AskRequest, AskResponse

router = APIRouter()


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
)
def ask_documents(
    request: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> AskResponse:
    """Answer a question using evidence from indexed documents."""

    result = rag_service.answer_question(
        question=request.question,
        n_results=request.n_results,
        document_id=request.document_id,
    )

    return AskResponse.model_validate(result.model_dump())
