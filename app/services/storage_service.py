# app/services/storage_service.py
import uuid
from sqlalchemy.orm import Session
from app.db.models import Document, Chunk, Conversation, Message
from typing import List, Type
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

class StorageService:
    def __init__(self, db_session: Session):
        self.logger = get_logger(__name__)
        self.db = db_session
        self.logger.debug("StorageService initialized")

    def create_document(self, title: str, filename: str = None, source_url: str = None, metadata: dict = None, doc_type: str = "pdf") -> Document:
        log_function_call(self.logger, "create_document", 
                         title=title, filename=filename, doc_type=doc_type)
        
        try:
            doc = Document(title=title, filename=filename, source_url=source_url, type=doc_type, doc_metadata=metadata or {})
            self.db.add(doc); self.db.commit(); self.db.refresh(doc)
            
            log_function_result(self.logger, "create_document", result=doc, document_id=doc.id)
            return doc
        except Exception as e:
            log_error(self.logger, e, {"title": title, "document_name": filename})
            raise

    def create_chunk(self, document_id: str, text: str, start_pos: int, end_pos: int, token_count: int) -> Chunk:
        log_function_call(self.logger, "create_chunk", 
                         document_id=document_id, text_length=len(text), token_count=token_count)
        
        try:
            # Convert string to UUID object for proper foreign key relationship
            chunk = Chunk(document_id=document_id, text=text, start_pos=start_pos, end_pos=end_pos, token_count=token_count)
            self.db.add(chunk); self.db.commit(); self.db.refresh(chunk)
            
            log_function_result(self.logger, "create_chunk", result=chunk, chunk_id=chunk.id)
            return chunk
        except ValueError as e:
            log_error(self.logger, e, {"document_id": document_id, "text_length": len(text), "error_type": "invalid_uuid"})
            raise ValueError(f"Invalid document ID format: {document_id}")
        except Exception as e:
            log_error(self.logger, e, {"document_id": document_id, "text_length": len(text)})
            raise

    def get_chunks_by_ids(self, ids: List[str]) -> List[Type[Chunk]]:
        log_function_call(self.logger, "get_chunks_by_ids", chunk_ids=ids, count=len(ids))
        
        try:
            # Convert string IDs to UUID objects for proper querying
            chunk_uuids = [chunk_id for chunk_id in ids]
            chunks = self.db.query(Chunk).filter(Chunk.id.in_(chunk_uuids)).all()
            log_function_result(self.logger, "get_chunks_by_ids", result=chunks, chunks_found=len(chunks))
            return chunks
        except ValueError as e:
            log_error(self.logger, e, {"chunk_ids": ids, "error_type": "invalid_uuid"})
            raise ValueError(f"Invalid chunk ID format in list: {ids}")
        except Exception as e:
            log_error(self.logger, e, {"chunk_ids": ids})
            raise

    def create_conversation(self, title: str = "Conversation") -> Conversation:
        log_function_call(self.logger, "create_conversation", title=title)
        
        try:
            conv = Conversation(title=title)
            self.db.add(conv); self.db.commit(); self.db.refresh(conv)
            
            log_function_result(self.logger, "create_conversation", result=conv, conversation_id=conv.id)
            return conv
        except Exception as e:
            log_error(self.logger, e, {"title": title})
            raise

    def create_message(self, conversation_id: str, role: str, text: str, retrieved_chunk_ids: List[str] = None) -> Message:
        log_function_call(self.logger, "create_message", 
                         conversation_id=conversation_id, role=role, text_length=len(text))
        
        try:
            # Convert string to UUID object for proper foreign key relationship
            msg = Message(conversation_id=conversation_id, role=role, text=text, retrieved_chunk_ids=retrieved_chunk_ids or [])
            self.db.add(msg); self.db.commit(); self.db.refresh(msg)
            
            log_function_result(self.logger, "create_message", result=msg, message_id=msg.id)
            return msg
        except ValueError as e:
            log_error(self.logger, e, {"conversation_id": conversation_id, "role": role, "error_type": "invalid_uuid"})
            raise ValueError(f"Invalid conversation ID format: {conversation_id}")
        except Exception as e:
            log_error(self.logger, e, {"conversation_id": conversation_id, "role": role})
            raise

    def get_conversation_by_id(self, conversation_id: str) -> Conversation:
        log_function_call(self.logger, "get_conversation_by_id", conversation_id=conversation_id)
        
        try:
            # Convert string to UUID object for proper querying
            conv = self.db.query(Conversation).get(conversation_id)
            log_function_result(self.logger, "get_conversation_by_id", result=conv, found=conv is not None)
            return conv
        except ValueError as e:
            log_error(self.logger, e, {"conversation_id": conversation_id, "error_type": "invalid_uuid"})
            raise ValueError(f"Invalid conversation ID format: {conversation_id}")
        except Exception as e:
            log_error(self.logger, e, {"conversation_id": conversation_id})
            raise

    def get_conversation_messages(self, conversation_id: str, limit: int=20) -> List[Type[Message]]:
        log_function_call(self.logger, "get_conversation_messages", conversation_id=conversation_id, limit=limit)
        
        try:
            # Get conversation and its messages
            conv = self.get_conversation_by_id(conversation_id)
            if not conv:
                log_function_result(self.logger, "get_conversation_messages", result=[], found=False)
                return []
            
            # Messages are already loaded via relationship, ordered by created_at
            messages = sorted(conv.messages, key=lambda m: m.created_at)
            
            # Return only the most recent messages up to the limit
            limited_messages = messages[-limit:] if limit > 0 else messages
            
            log_function_result(self.logger, "get_conversation_messages", result=limited_messages, 
                              messages_count=len(limited_messages), total_messages=len(messages), limit=limit)
            return limited_messages
        except Exception as e:
            log_error(self.logger, e, {"conversation_id": conversation_id, "limit": limit})
            raise

    def get_documents(self) -> List[Type[Document]]:
        log_function_call(self.logger, "Fetching all the documents.")

        try:
            documents = self.db.query(Document).all()
            log_function_result(self.logger, "get_conversation_by_id", result=documents, found=len(documents) is not None)
            return documents
        except Exception as e:
            log_error(self.logger, e, {"error": "Database error."})
            raise
