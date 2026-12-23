from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.schemas import AskRequest, AskResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, service: RAGService = Depends(get_rag_service)):
    return service.ask(body.question, body.top_k)