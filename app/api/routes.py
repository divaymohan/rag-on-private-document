# TODO: Implement your API endpoints here
# app/api/routes.py
from typing import List, Type

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from app.api.models import (
    ChatRequest, ChatResponse, ChatMessage,
    SearchRequest, SearchResponse, DocumentChunk
)
from app.db.models import Document
from app.deps.dependencies import get_storage_service, get_rag_service, get_ingestion_service
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService
from app.services.storage_service import StorageService
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

router = APIRouter()
logger = get_logger(__name__)


@router.post("/conversations")
def start_conversation(storage_service: StorageService = Depends(get_storage_service)):
    """Start a new conversation."""
    log_function_call(logger, "start_conversation")
    
    try:
        conv = storage_service.create_conversation()
        result = {"conversation_id": conv.id}
        
        log_function_result(logger, "start_conversation", result=result, conversation_id=conv.id)
        return result
        
    except Exception as e:
        log_error(logger, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat", response_model=ChatResponse)
async def chat(
        request: ChatRequest,
        storage_service: StorageService = Depends(get_storage_service),
        rag_service: RAGService = Depends(get_rag_service)
):
    """Handle chat completions with RAG."""
    log_function_call(logger, "chat", 
                     conversation_id=request.conversation_id, 
                     messages_count=len(request.messages))
    
    try:
        # Validate conversation exists if provided
        if request.conversation_id:
            conv = storage_service.get_conversation_by_id(conversation_id=request.conversation_id)
            if not conv:
                logger.warning("Conversation not found", extra={"conversation_id": request.conversation_id})
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            # Create new conversation
            conv = storage_service.create_conversation()
            request.conversation_id = conv.id
            logger.info("Created new conversation", extra={"conversation_id": conv.id})
        
        # Get the last user message
        user_message = None
        for msg in reversed(request.messages):
            if msg.role == "user":
                user_message = msg.content
                break
        
        if not user_message:
            logger.warning("No user message found in request")
            raise HTTPException(status_code=400, detail="No user message found")
        
        logger.debug("Processing user message", extra={
            "conversation_id": request.conversation_id,
            "message_length": len(user_message)
        })
        
        # Use RAG to get answer
        answer, sims, raw = await rag_service.ask(request.conversation_id, user_message, top_k=5)
        
        # Create response message
        response_message = ChatMessage(role="assistant", content=answer)
        
        # Prepare sources
        sources = []
        if sims:
            sources = [{"chunk_id": cid, "score": float(score)} for cid, score in sims]
        
        # Prepare usage info
        usage_info = None
        if raw and hasattr(raw, 'usage') and raw.usage:
            usage_info = {
                "prompt_tokens": raw.usage.prompt_tokens, 
                "completion_tokens": raw.usage.completion_tokens, 
                "total_tokens": raw.usage.total_tokens
            }
        
        response = ChatResponse(
            message=response_message,
            conversation_id=str(request.conversation_id),
            sources=sources,
            usage=usage_info
        )
        
        logger.info("Successfully processed chat request", extra={
            "conversation_id": request.conversation_id,
            "answer_length": len(answer),
            "sources_count": len(sources),
            "usage": usage_info
        })
        
        log_function_result(logger, "chat", result=response, 
                          conversation_id=request.conversation_id, sources_count=len(sources))
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        log_error(logger, e, {"conversation_id": request.conversation_id})
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest, rag_service: RAGService = Depends(get_rag_service)):
    """Search for relevant document chunks."""
    log_function_call(logger, "search", query=request.query, limit=request.limit)
    
    try:
        chunks, sims = rag_service.retrieve(request.query, top_k=request.limit)
        
        # Convert to DocumentChunk format
        results = []
        for i, chunk in enumerate(chunks):
            chunk_data = DocumentChunk(
                chunk_id=str(chunk.id),
                text=chunk.text,
                metadata={
                    "document_id": chunk.document_id,
                    "start_pos": chunk.start_pos,
                    "end_pos": chunk.end_pos,
                    "token_count": chunk.token_count
                },
                similarity_score=float(sims[i][1]) if i < len(sims) else None
            )
            results.append(chunk_data)
        
        response = SearchResponse(
            query=request.query,
            results=results,
            total_found=len(results)
        )
        
        logger.info("Successfully processed search request", extra={
            "query": request.query,
            "results_found": len(results),
            "limit": request.limit
        })
        
        log_function_result(logger, "search", result=response, results_found=len(results))
        return response
        
    except Exception as e:
        log_error(logger, e, {"query": request.query, "limit": request.limit})
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/upload")
def upload_document(
    file: UploadFile = File(...),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
):
    """Upload and process a document."""
    log_function_call(logger, "upload_document", 
                     filename=file.filename, content_type=file.content_type)
    
    try:
        document = ingestion_service.ingest_file(file)
        result = {
            "document_id": document.id,
            "filename": document.filename,
            "title": document.title,
            "message": "Document uploaded and processed successfully"
        }
        
        logger.info("Successfully uploaded and processed document", extra={
            "document_id": document.id,
            "document_name": document.filename
        })
        
        log_function_result(logger, "upload_document", result=result, document_id=document.id)
        return result
        
    except Exception as e:
        log_error(logger, e, {"document_name": file.filename})
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
def list_documents(storage_service: StorageService = Depends(get_storage_service)):
    """List all uploaded documents."""
    log_function_call(logger, "list_documents")
    
    try:
        documents: List[Type[Document]] = storage_service.get_documents()
        
        result = [
            {
                "id": doc.id,
                "title": doc.title,
                "filename": doc.filename,
                "source_url": doc.source_url,
                "created_at": doc.created_at,
                "chunk_count": len(doc.chunks)
            }
            for doc in documents
        ]
        
        logger.info("Successfully listed documents", extra={"documents_count": len(result)})
        log_function_result(logger, "list_documents", result=result, documents_count=len(result))
        return result
        
    except Exception as e:
        log_error(logger, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: str, storage_service: StorageService = Depends(get_storage_service)):
    """Get all messages in a conversation."""
    log_function_call(logger, "get_conversation_messages", conversation_id=conversation_id)
    
    try:
        conv = storage_service.get_conversation_by_id(conversation_id=conversation_id)
        if not conv:
            logger.warning("Conversation not found", extra={"conversation_id": conversation_id})
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        messages = []
        for msg in conv.messages:
            messages.append({
                "id": msg.id,
                "role": msg.role,
                "content": msg.text,
                "retrieved_chunk_ids": msg.retrieved_chunk_ids,
                "created_at": msg.created_at
            })
        
        result = {"conversation_id": conversation_id, "messages": messages}
        
        logger.info("Successfully retrieved conversation messages", extra={
            "conversation_id": conversation_id,
            "messages_count": len(messages)
        })
        
        log_function_result(logger, "get_conversation_messages", result=result, 
                          messages_count=len(messages))
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        log_error(logger, e, {"conversation_id": conversation_id})
        raise HTTPException(status_code=500, detail=str(e))
