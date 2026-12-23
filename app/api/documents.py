from fastapi import APIRouter, Depends, UploadFile, status

from app.api.dependencies import get_document_service, get_vector_store
from app.schemas import DeleteResponse, DocumentInfo, DocumentList
from app.services.document_service import DocumentService
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/documents", tags=["documents"])


# Plain "def": FastAPI runs blocking work like this in a thread pool.
@router.post(
    "/upload", response_model=DocumentInfo, status_code=status.HTTP_201_CREATED
)
def upload(
    file: UploadFile, service: DocumentService = Depends(get_document_service)
):
    return service.ingest(file.filename or "", file.file)


@router.get("", response_model=DocumentList)
def list_documents(store: VectorStore = Depends(get_vector_store)):
    documents = store.list_documents()
    return {"documents": documents, "total": len(documents)}


@router.delete("/{document_id}", response_model=DeleteResponse)
def delete_document(
    document_id: str, store: VectorStore = Depends(get_vector_store)
):
    return {"document_id": document_id, "deleted_chunks": store.delete(document_id)}