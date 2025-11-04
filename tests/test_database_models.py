"""
Unit tests for SQLAlchemy database models
"""
import pytest
from unittest.mock import Mock, patch
import uuid
from datetime import datetime
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError

from app.db.models import Document, Chunk, Conversation, Message, Metadata
from app.db.base import Base


class TestDatabaseModels:
    """Test SQLAlchemy database models"""
    
    @pytest.fixture
    def in_memory_db(self):
        """Create in-memory SQLite database for testing"""
        engine = create_engine("sqlite:///:memory:", echo=False)
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)
        session = Session()
        yield session
        session.close()
    
    def test_document_creation(self, in_memory_db):
        """Test Document model creation"""
        doc = Document(
            title="Test Document",
            filename="test.pdf",
            source_url="https://example.com/test.pdf",
            type="pdf",
            doc_metadata={"pages": 10, "file_size": 1024}
        )
        
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        assert doc.id is not None
        assert isinstance(doc.id, uuid.UUID)
        assert doc.title == "Test Document"
        assert doc.filename == "test.pdf"
        assert doc.source_url == "https://example.com/test.pdf"
        assert doc.type == "pdf"
        assert doc.doc_metadata == {"pages": 10, "file_size": 1024}
        assert isinstance(doc.created_at, datetime)
        assert doc.chunks == []
    
    def test_document_minimal_creation(self, in_memory_db):
        """Test Document model creation with minimal fields"""
        doc = Document(
            title="Minimal Document",
            type="pdf"
        )
        
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        assert doc.id is not None
        assert doc.title == "Minimal Document"
        assert doc.filename is None
        assert doc.source_url is None
        assert doc.type == "pdf"
        assert doc.doc_metadata == {}
        assert isinstance(doc.created_at, datetime)
    
    def test_document_required_fields(self, in_memory_db):
        """Test Document model with required fields only"""
        # Test missing title
        with pytest.raises(IntegrityError):
            doc = Document(type="pdf")
            in_memory_db.add(doc)
            in_memory_db.commit()
        
        in_memory_db.rollback()
        
        # Test missing type
        with pytest.raises(IntegrityError):
            doc = Document(title="Test")
            in_memory_db.add(doc)
            in_memory_db.commit()
    
    def test_chunk_creation(self, in_memory_db):
        """Test Chunk model creation"""
        # First create a document
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        # Create a chunk
        chunk = Chunk(
            document_id=doc.id,
            index=0,
            text="This is a test chunk with some content about machine learning.",
            start_pos=0,
            end_pos=100,
            token_count=15
        )
        
        in_memory_db.add(chunk)
        in_memory_db.commit()
        in_memory_db.refresh(chunk)
        
        assert chunk.id is not None
        assert isinstance(chunk.id, uuid.UUID)
        assert chunk.document_id == doc.id
        assert chunk.index == 0
        assert chunk.text == "This is a test chunk with some content about machine learning."
        assert chunk.start_pos == 0
        assert chunk.end_pos == 100
        assert chunk.token_count == 15
        assert isinstance(chunk.created_at, datetime)
        assert chunk.document == doc
    
    def test_chunk_foreign_key_relationship(self, in_memory_db):
        """Test Chunk foreign key relationship with Document"""
        # Create document
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        # Create chunk
        chunk = Chunk(
            document_id=doc.id,
            index=0,
            text="Test chunk",
            start_pos=0,
            end_pos=50,
            token_count=10
        )
        
        in_memory_db.add(chunk)
        in_memory_db.commit()
        in_memory_db.refresh(chunk)
        
        # Test relationship
        assert chunk.document == doc
        assert chunk in doc.chunks
    
    def test_chunk_invalid_foreign_key(self, in_memory_db):
        """Test Chunk with invalid foreign key"""
        invalid_doc_id = uuid.uuid4()
        
        with pytest.raises(IntegrityError):
            chunk = Chunk(
                document_id=invalid_doc_id,
                index=0,
                text="Test chunk",
                start_pos=0,
                end_pos=50,
                token_count=10
            )
            in_memory_db.add(chunk)
            in_memory_db.commit()
    
    def test_conversation_creation(self, in_memory_db):
        """Test Conversation model creation"""
        conv = Conversation(
            title="Test Conversation",
            doc_metadata={"user_id": "user123", "session_id": "session456"}
        )
        
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        assert conv.id is not None
        assert isinstance(conv.id, uuid.UUID)
        assert conv.title == "Test Conversation"
        assert conv.doc_metadata == {"user_id": "user123", "session_id": "session456"}
        assert isinstance(conv.created_at, datetime)
        assert conv.messages == []
    
    def test_conversation_default_values(self, in_memory_db):
        """Test Conversation model with default values"""
        conv = Conversation()
        
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        assert conv.id is not None
        assert conv.title == "Conversation"  # Default value
        assert conv.doc_metadata == {}  # Default value
        assert isinstance(conv.created_at, datetime)
    
    def test_message_creation(self, in_memory_db):
        """Test Message model creation"""
        # First create a conversation
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        # Create a message
        msg = Message(
            conversation_id=conv.id,
            role="user",
            text="Hello, how are you?",
            retrieved_chunk_ids=["chunk1", "chunk2"]
        )
        
        in_memory_db.add(msg)
        in_memory_db.commit()
        in_memory_db.refresh(msg)
        
        assert msg.id is not None
        assert isinstance(msg.id, uuid.UUID)
        assert msg.conversation_id == conv.id
        assert msg.role == "user"
        assert msg.text == "Hello, how are you?"
        assert msg.retrieved_chunk_ids == ["chunk1", "chunk2"]
        assert isinstance(msg.created_at, datetime)
        assert msg.conversation == conv
    
    def test_message_foreign_key_relationship(self, in_memory_db):
        """Test Message foreign key relationship with Conversation"""
        # Create conversation
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        # Create message
        msg = Message(
            conversation_id=conv.id,
            role="assistant",
            text="I'm doing well, thank you!",
            retrieved_chunk_ids=[]
        )
        
        in_memory_db.add(msg)
        in_memory_db.commit()
        in_memory_db.refresh(msg)
        
        # Test relationship
        assert msg.conversation == conv
        assert msg in conv.messages
    
    def test_message_invalid_foreign_key(self, in_memory_db):
        """Test Message with invalid foreign key"""
        invalid_conv_id = uuid.uuid4()
        
        with pytest.raises(IntegrityError):
            msg = Message(
                conversation_id=invalid_conv_id,
                role="user",
                text="Test message",
                retrieved_chunk_ids=[]
            )
            in_memory_db.add(msg)
            in_memory_db.commit()
    
    def test_message_default_values(self, in_memory_db):
        """Test Message model with default values"""
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        msg = Message(
            conversation_id=conv.id,
            role="user",
            text="Test message"
        )
        
        in_memory_db.add(msg)
        in_memory_db.commit()
        in_memory_db.refresh(msg)
        
        assert msg.retrieved_chunk_ids == []  # Default value
        assert isinstance(msg.created_at, datetime)
    
    def test_metadata_creation(self, in_memory_db):
        """Test Metadata model creation"""
        # First create a document and chunk
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        chunk = Chunk(
            document_id=doc.id,
            index=0,
            text="Test chunk",
            start_pos=0,
            end_pos=50,
            token_count=10
        )
        in_memory_db.add(chunk)
        in_memory_db.commit()
        in_memory_db.refresh(chunk)
        
        # Create metadata
        metadata = Metadata(
            chunk_id=chunk.id,
            key="category",
            value="legal"
        )
        
        in_memory_db.add(metadata)
        in_memory_db.commit()
        in_memory_db.refresh(metadata)
        
        assert metadata.id is not None
        assert isinstance(metadata.id, uuid.UUID)
        assert metadata.chunk_id == chunk.id
        assert metadata.key == "category"
        assert metadata.value == "legal"
        assert isinstance(metadata.created_at, datetime)
    
    def test_metadata_foreign_key_relationship(self, in_memory_db):
        """Test Metadata foreign key relationship with Chunk"""
        # Create document and chunk
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        chunk = Chunk(
            document_id=doc.id,
            index=0,
            text="Test chunk",
            start_pos=0,
            end_pos=50,
            token_count=10
        )
        in_memory_db.add(chunk)
        in_memory_db.commit()
        in_memory_db.refresh(chunk)
        
        # Create metadata
        metadata = Metadata(
            chunk_id=chunk.id,
            key="page_number",
            value="1"
        )
        
        in_memory_db.add(metadata)
        in_memory_db.commit()
        in_memory_db.refresh(metadata)
        
        # Test relationship (if implemented)
        # Note: The current model doesn't define a relationship back to chunk
        # This test verifies the foreign key constraint works
        assert metadata.chunk_id == chunk.id
    
    def test_metadata_invalid_foreign_key(self, in_memory_db):
        """Test Metadata with invalid foreign key"""
        invalid_chunk_id = uuid.uuid4()
        
        with pytest.raises(IntegrityError):
            metadata = Metadata(
                chunk_id=invalid_chunk_id,
                key="test_key",
                value="test_value"
            )
            in_memory_db.add(metadata)
            in_memory_db.commit()
    
    def test_document_chunks_relationship(self, in_memory_db):
        """Test Document-Chunks relationship"""
        # Create document
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        # Create multiple chunks
        chunks = []
        for i in range(3):
            chunk = Chunk(
                document_id=doc.id,
                index=i,
                text=f"Chunk {i} content",
                start_pos=i * 100,
                end_pos=(i + 1) * 100,
                token_count=10
            )
            chunks.append(chunk)
            in_memory_db.add(chunk)
        
        in_memory_db.commit()
        
        # Refresh document to get updated chunks
        in_memory_db.refresh(doc)
        
        # Test relationship
        assert len(doc.chunks) == 3
        for i, chunk in enumerate(doc.chunks):
            assert chunk.index == i
            assert chunk.text == f"Chunk {i} content"
            assert chunk.document == doc
    
    def test_conversation_messages_relationship(self, in_memory_db):
        """Test Conversation-Messages relationship"""
        # Create conversation
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        # Create multiple messages
        messages = []
        for i, role in enumerate(["user", "assistant", "user"]):
            msg = Message(
                conversation_id=conv.id,
                role=role,
                text=f"Message {i}",
                retrieved_chunk_ids=[]
            )
            messages.append(msg)
            in_memory_db.add(msg)
        
        in_memory_db.commit()
        
        # Refresh conversation to get updated messages
        in_memory_db.refresh(conv)
        
        # Test relationship
        assert len(conv.messages) == 3
        for i, msg in enumerate(conv.messages):
            assert msg.text == f"Message {i}"
            assert msg.conversation == conv
    
    def test_model_timestamps(self, in_memory_db):
        """Test that all models have proper timestamps"""
        # Create all model instances
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        chunk = Chunk(
            document_id=doc.id,
            index=0,
            text="Test chunk",
            start_pos=0,
            end_pos=50,
            token_count=10
        )
        in_memory_db.add(chunk)
        in_memory_db.commit()
        in_memory_db.refresh(chunk)
        
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        msg = Message(
            conversation_id=conv.id,
            role="user",
            text="Test message",
            retrieved_chunk_ids=[]
        )
        in_memory_db.add(msg)
        in_memory_db.commit()
        in_memory_db.refresh(msg)
        
        metadata = Metadata(
            chunk_id=chunk.id,
            key="test_key",
            value="test_value"
        )
        in_memory_db.add(metadata)
        in_memory_db.commit()
        in_memory_db.refresh(metadata)
        
        # Test timestamps
        assert isinstance(doc.created_at, datetime)
        assert isinstance(chunk.created_at, datetime)
        assert isinstance(conv.created_at, datetime)
        assert isinstance(msg.created_at, datetime)
        assert isinstance(metadata.created_at, datetime)
        
        # All timestamps should be recent
        now = datetime.utcnow()
        for model in [doc, chunk, conv, msg, metadata]:
            assert (now - model.created_at).total_seconds() < 5  # Within 5 seconds
    
    def test_model_json_metadata(self, in_memory_db):
        """Test JSON metadata fields"""
        # Test Document metadata
        doc_metadata = {
            "pages": 10,
            "file_size": 1024,
            "nested": {
                "key": "value",
                "list": [1, 2, 3]
            }
        }
        
        doc = Document(
            title="Test Document",
            type="pdf",
            doc_metadata=doc_metadata
        )
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        assert doc.doc_metadata == doc_metadata
        assert doc.doc_metadata["nested"]["key"] == "value"
        assert doc.doc_metadata["nested"]["list"] == [1, 2, 3]
        
        # Test Conversation metadata
        conv_metadata = {
            "user_id": "user123",
            "session_id": "session456",
            "settings": {
                "temperature": 0.7,
                "model": "gpt-4"
            }
        }
        
        conv = Conversation(
            title="Test Conversation",
            doc_metadata=conv_metadata
        )
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        assert conv.doc_metadata == conv_metadata
        assert conv.doc_metadata["settings"]["temperature"] == 0.7
        
        # Test Message retrieved_chunk_ids
        chunk_ids = ["chunk1", "chunk2", "chunk3"]
        
        msg = Message(
            conversation_id=conv.id,
            role="assistant",
            text="Test message",
            retrieved_chunk_ids=chunk_ids
        )
        in_memory_db.add(msg)
        in_memory_db.commit()
        in_memory_db.refresh(msg)
        
        assert msg.retrieved_chunk_ids == chunk_ids
        assert len(msg.retrieved_chunk_ids) == 3
    
    def test_model_unique_ids(self, in_memory_db):
        """Test that all models generate unique IDs"""
        # Create multiple instances of each model
        docs = []
        for i in range(3):
            doc = Document(title=f"Document {i}", type="pdf")
            docs.append(doc)
            in_memory_db.add(doc)
        
        in_memory_db.commit()
        
        # Refresh all documents
        for doc in docs:
            in_memory_db.refresh(doc)
        
        # Test unique IDs
        doc_ids = [doc.id for doc in docs]
        assert len(set(doc_ids)) == 3  # All IDs should be unique
        
        # Test with other models
        convs = []
        for i in range(3):
            conv = Conversation(title=f"Conversation {i}")
            convs.append(conv)
            in_memory_db.add(conv)
        
        in_memory_db.commit()
        
        for conv in convs:
            in_memory_db.refresh(conv)
        
        conv_ids = [conv.id for conv in convs]
        assert len(set(conv_ids)) == 3  # All IDs should be unique
    
    def test_model_string_representations(self, in_memory_db):
        """Test model string representations"""
        doc = Document(title="Test Document", type="pdf")
        in_memory_db.add(doc)
        in_memory_db.commit()
        in_memory_db.refresh(doc)
        
        # Test that models can be converted to strings
        doc_str = str(doc)
        assert "Document" in doc_str
        assert "Test Document" in doc_str
        
        # Test with other models
        conv = Conversation(title="Test Conversation")
        in_memory_db.add(conv)
        in_memory_db.commit()
        in_memory_db.refresh(conv)
        
        conv_str = str(conv)
        assert "Conversation" in conv_str
        assert "Test Conversation" in conv_str
