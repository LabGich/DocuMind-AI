from fastapi import FastAPI

from backend.exception_handlers import register_exception_handlers
from backend.routes.documents import router as documents_router
from backend.routes.health import router as health_router
from backend.routes.questions import router as questions_router

app = FastAPI(
    title="DocuMind AI",
    description="An AI-powered document intelligence assistant.",
    version="0.1.0",
)

register = register_exception_handlers(app)


@app.get("/", tags=["General"])
async def home() -> dict[str, str]:
    return {
        "application": "DocuMind AI",
        "message": "Welcome to DocuMind AI server",
        "version": "0.1.0",
    }


app.include_router(health_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1/documents", tags=["Documents"])
app.include_router(questions_router, prefix="/api/v1/ask", tags=["Questions"])
