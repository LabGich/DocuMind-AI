
"""Application health and readiness endpoints."""

import logging

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from documind_ai.core.config import get_settings
from documind_ai.vector_store.chroma_store import ChromaStore

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Return the existing application health response."""

    return {
        "status": "healthy",
        "application": "DocuMind AI",
    }


@router.get("/health/live", tags=["Health"])
async def liveness_check() -> dict[str, str]:
    """Confirm that the application process is running."""

    return {
        "status": "alive",
        "application": "DocuMind AI",
    }


@router.get("/health/ready", tags=["Health"])
def readiness_check() -> JSONResponse:
    """Check whether application configuration and ChromaDB are available."""

    checks = {
        "configuration": "ok",
        "vector_store": "not_checked",
    }

    try:
        get_settings()
    except Exception:
        logger.exception("Application configuration readiness check failed.")
        checks["configuration"] = "unavailable"

    if checks["configuration"] == "ok":
        try:
            ChromaStore().count()
            checks["vector_store"] = "ok"
        except Exception:
            logger.exception("Vector store readiness check failed.")
            checks["vector_store"] = "unavailable"

    ready = all(value == "ok" for value in checks.values())

    response = {
        "status": "ready" if ready else "not_ready",
        "application": "DocuMind AI",
        "checks": checks,
    }

    return JSONResponse(
        status_code=(
            status.HTTP_200_OK
            if ready
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content=response,
    )
