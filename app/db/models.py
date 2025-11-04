# Database models for RAG pipeline
import uuid
from datetime import datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import JSON, TEXT, Boolean, Column, LargeBinary, DateTime, Integer, String, func, ForeignKey, BLOB, \
    Text, UUID
from sqlalchemy.orm import relationship

from app.db.base import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String, nullable=False)
    filename = Column(String, nullable=True)
    source_url = Column(String, nullable=True)
    type = Column(String, nullable=False)  # 'scheduled', 'api', or 'manual_test'
    doc_metadata = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship("Chunk", back_populates="document")

class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"))
    index = Column(Integer)
    text = Column(TEXT)
    start_pos = Column(Integer)
    end_pos = Column(Integer)
    vector = Column(VECTOR(1536))  # Legacy binary storage
    # Note: vector column will be added via migration for pgvector support
    token_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")

class Metadata(Base):
    __tablename__ = "metadata"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("chunks.id"))
    key = Column(TEXT)
    value = Column(TEXT)
    created_at = Column(DateTime, server_default=func.now())

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String, default="Conversation")
    doc_metadata = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    messages = relationship("Message", back_populates="conversation")

class Message(Base):
    __tablename__ = "messages"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id"))
    role = Column(String)  # user/assistant/system
    text = Column(Text)
    retrieved_chunk_ids = Column(JSON, default=[])  # store which chunks used
    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="messages")
