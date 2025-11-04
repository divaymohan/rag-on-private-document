"""
Unit tests for StorageService
"""
import pytest
from unittest.mock import Mock, AsyncMock
import uuid
from datetime import datetime

from app.services.storage_service import StorageService
from app.db.models import Document, Chunk, Conversation, Message


class TestStorageService:
    """Test StorageService functionality"""
    
    @pytest.fixture
    def mock_db_session(self):
        """Mock database session"""
        session = Mock()
        session.add = Mock()
        session.commit = Mock()
        session.refresh = Mock()
        session.query = Mock()
        return session
    
    @pytest.fixture
    def storage_service(self, mock_db_session):
        """Create StorageService instance with mocked database session"""
        return StorageService(mock_db_session)
    
    def test_storage_service_initialization(self, mock_db_session):
        """Test StorageService initialization"""
        service = StorageService(mock_db_session)
        assert service.db == mock_db_session
    
    def test_create_document_success(self, storage_service, mock_db_session):
        """Test successful document creation"""
        # Arrange
        title = "Test Document"
        filename = "test.pdf"
        source_url = "https://example.com/test.pdf"
        metadata = {"file_type": "pdf", "pages": 10}
        doc_type = "pdf"
        
        # Mock document creation
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_document.title = title
        mock_document.filename = filename
        mock_document.source_url = source_url
        mock_document.type = doc_type
        mock_document.doc_metadata = metadata
        
        # Act
        with patch('app.services.storage_service.Document', return_value=mock_document):
            result = storage_service.create_document(
                title=title,
                filename=filename,
                source_url=source_url,
                metadata=metadata,
                doc_type=doc_type
            )
        
        # Assert
        assert result == mock_document
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_document)
    
    def test_create_document_minimal_params(self, storage_service, mock_db_session):
        """Test document creation with minimal parameters"""
        # Arrange
        title = "Test Document"
        
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_document.title = title
        mock_document.filename = None
        mock_document.source_url = None
        mock_document.type = "pdf"
        mock_document.doc_metadata = {}
        
        # Act
        with patch('app.services.storage_service.Document', return_value=mock_document):
            result = storage_service.create_document(title=title)
        
        # Assert
        assert result == mock_document
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_document)
    
    def test_create_document_database_error(self, storage_service, mock_db_session):
        """Test document creation with database error"""
        # Arrange
        title = "Test Document"
        mock_db_session.add.side_effect = Exception("Database error")
        
        # Act & Assert
        with patch('app.services.storage_service.Document'):
            with pytest.raises(Exception, match="Database error"):
                storage_service.create_document(title=title)
    
    def test_create_chunk_success(self, storage_service, mock_db_session):
        """Test successful chunk creation"""
        # Arrange
        document_id = str(uuid.uuid4())
        text = "This is a test chunk with some content about machine learning."
        start_pos = 0
        end_pos = 100
        token_count = 15
        
        mock_chunk = Mock()
        mock_chunk.id = "chunk1"
        mock_chunk.document_id = document_id
        mock_chunk.text = text
        mock_chunk.start_pos = start_pos
        mock_chunk.end_pos = end_pos
        mock_chunk.token_count = token_count
        
        # Act
        with patch('app.services.storage_service.Chunk', return_value=mock_chunk):
            result = storage_service.create_chunk(
                document_id=document_id,
                text=text,
                start_pos=start_pos,
                end_pos=end_pos,
                token_count=token_count
            )
        
        # Assert
        assert result == mock_chunk
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_chunk)
    
    def test_create_chunk_invalid_uuid(self, storage_service, mock_db_session):
        """Test chunk creation with invalid UUID"""
        # Arrange
        invalid_document_id = "invalid-uuid"
        text = "Test chunk"
        
        # Act & Assert
        with patch('app.services.storage_service.Chunk', side_effect=ValueError("Invalid UUID")):
            with pytest.raises(ValueError, match="Invalid document ID format"):
                storage_service.create_chunk(
                    document_id=invalid_document_id,
                    text=text,
                    start_pos=0,
                    end_pos=100,
                    token_count=10
                )
    
    def test_get_chunks_by_ids_success(self, storage_service, mock_db_session):
        """Test successful retrieval of chunks by IDs"""
        # Arrange
        chunk_ids = ["chunk1", "chunk2", "chunk3"]
        
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk1.text = "Chunk 1 content"
        
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        mock_chunk2.text = "Chunk 2 content"
        
        mock_chunk3 = Mock()
        mock_chunk3.id = "chunk3"
        mock_chunk3.text = "Chunk 3 content"
        
        mock_query = Mock()
        mock_query.filter.return_value.all.return_value = [mock_chunk1, mock_chunk2, mock_chunk3]
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = storage_service.get_chunks_by_ids(chunk_ids)
        
        # Assert
        assert len(result) == 3
        assert result[0].id == "chunk1"
        assert result[1].id == "chunk2"
        assert result[2].id == "chunk3"
        
        mock_db_session.query.assert_called_once_with(Chunk)
        mock_query.filter.assert_called_once()
        mock_query.filter.return_value.all.assert_called_once()
    
    def test_get_chunks_by_ids_empty_list(self, storage_service, mock_db_session):
        """Test retrieval of chunks with empty ID list"""
        # Arrange
        chunk_ids = []
        
        mock_query = Mock()
        mock_query.filter.return_value.all.return_value = []
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = storage_service.get_chunks_by_ids(chunk_ids)
        
        # Assert
        assert len(result) == 0
        mock_db_session.query.assert_called_once_with(Chunk)
    
    def test_get_chunks_by_ids_invalid_uuid(self, storage_service, mock_db_session):
        """Test retrieval of chunks with invalid UUID"""
        # Arrange
        invalid_chunk_ids = ["invalid-uuid"]
        mock_db_session.query.side_effect = ValueError("Invalid UUID")
        
        # Act & Assert
        with pytest.raises(ValueError, match="Invalid chunk ID format"):
            storage_service.get_chunks_by_ids(invalid_chunk_ids)
    
    @pytest.mark.asyncio
    async def test_create_conversation_success(self, storage_service, mock_db_session):
        """Test successful conversation creation"""
        # Arrange
        title = "Test Conversation"
        
        mock_conversation = Mock()
        mock_conversation.id = "conv1"
        mock_conversation.title = title
        
        # Act
        with patch('app.services.storage_service.Conversation', return_value=mock_conversation):
            result = await storage_service.create_conversation(title=title)
        
        # Assert
        assert result == mock_conversation
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_conversation)
    
    @pytest.mark.asyncio
    async def test_create_conversation_default_title(self, storage_service, mock_db_session):
        """Test conversation creation with default title"""
        # Arrange
        mock_conversation = Mock()
        mock_conversation.id = "conv1"
        mock_conversation.title = "Conversation"
        
        # Act
        with patch('app.services.storage_service.Conversation', return_value=mock_conversation):
            result = await storage_service.create_conversation()
        
        # Assert
        assert result == mock_conversation
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_conversation)
    
    @pytest.mark.asyncio
    async def test_create_conversation_database_error(self, storage_service, mock_db_session):
        """Test conversation creation with database error"""
        # Arrange
        title = "Test Conversation"
        mock_db_session.add.side_effect = Exception("Database error")
        
        # Act & Assert
        with patch('app.services.storage_service.Conversation'):
            with pytest.raises(Exception, match="Database error"):
                await storage_service.create_conversation(title=title)
    
    @pytest.mark.asyncio
    async def test_create_message_success(self, storage_service, mock_db_session):
        """Test successful message creation"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        role = "user"
        text = "Hello, how are you?"
        retrieved_chunk_ids = ["chunk1", "chunk2"]
        
        mock_message = Mock()
        mock_message.id = "msg1"
        mock_message.conversation_id = conversation_id
        mock_message.role = role
        mock_message.text = text
        mock_message.retrieved_chunk_ids = retrieved_chunk_ids
        
        # Act
        with patch('app.services.storage_service.Message', return_value=mock_message):
            result = await storage_service.create_message(
                conversation_id=conversation_id,
                role=role,
                text=text,
                retrieved_chunk_ids=retrieved_chunk_ids
            )
        
        # Assert
        assert result == mock_message
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_message)
    
    @pytest.mark.asyncio
    async def test_create_message_no_retrieved_chunks(self, storage_service, mock_db_session):
        """Test message creation without retrieved chunks"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        role = "assistant"
        text = "I'm doing well, thank you!"
        
        mock_message = Mock()
        mock_message.id = "msg1"
        mock_message.conversation_id = conversation_id
        mock_message.role = role
        mock_message.text = text
        mock_message.retrieved_chunk_ids = []
        
        # Act
        with patch('app.services.storage_service.Message', return_value=mock_message):
            result = await storage_service.create_message(
                conversation_id=conversation_id,
                role=role,
                text=text
            )
        
        # Assert
        assert result == mock_message
        mock_db_session.add.assert_called_once()
        mock_db_session.commit.assert_called_once()
        mock_db_session.refresh.assert_called_once_with(mock_message)
    
    @pytest.mark.asyncio
    async def test_create_message_invalid_uuid(self, storage_service, mock_db_session):
        """Test message creation with invalid UUID"""
        # Arrange
        invalid_conversation_id = "invalid-uuid"
        role = "user"
        text = "Test message"
        
        # Act & Assert
        with patch('app.services.storage_service.Message', side_effect=ValueError("Invalid UUID")):
            with pytest.raises(ValueError, match="Invalid conversation ID format"):
                await storage_service.create_message(
                    conversation_id=invalid_conversation_id,
                    role=role,
                    text=text
                )
    
    @pytest.mark.asyncio
    async def test_get_conversation_by_id_success(self, storage_service, mock_db_session):
        """Test successful conversation retrieval by ID"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        
        mock_conversation = Mock()
        mock_conversation.id = conversation_id
        mock_conversation.title = "Test Conversation"
        
        mock_db_session.query.return_value.get.return_value = mock_conversation
        
        # Act
        result = await storage_service.get_conversation_by_id(conversation_id)
        
        # Assert
        assert result == mock_conversation
        mock_db_session.query.assert_called_once_with(Conversation)
        mock_db_session.query.return_value.get.assert_called_once_with(conversation_id)
    
    @pytest.mark.asyncio
    async def test_get_conversation_by_id_not_found(self, storage_service, mock_db_session):
        """Test conversation retrieval with non-existent ID"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        mock_db_session.query.return_value.get.return_value = None
        
        # Act
        result = await storage_service.get_conversation_by_id(conversation_id)
        
        # Assert
        assert result is None
        mock_db_session.query.assert_called_once_with(Conversation)
        mock_db_session.query.return_value.get.assert_called_once_with(conversation_id)
    
    @pytest.mark.asyncio
    async def test_get_conversation_by_id_invalid_uuid(self, storage_service, mock_db_session):
        """Test conversation retrieval with invalid UUID"""
        # Arrange
        invalid_conversation_id = "invalid-uuid"
        mock_db_session.query.side_effect = ValueError("Invalid UUID")
        
        # Act & Assert
        with pytest.raises(ValueError, match="Invalid conversation ID format"):
            await storage_service.get_conversation_by_id(invalid_conversation_id)
    
    @pytest.mark.asyncio
    async def test_get_conversation_messages_success(self, storage_service, mock_db_session):
        """Test successful retrieval of conversation messages"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        limit = 10
        
        # Mock conversation
        mock_conversation = Mock()
        mock_conversation.id = conversation_id
        
        # Mock messages
        mock_msg1 = Mock()
        mock_msg1.created_at = datetime(2023, 1, 1, 10, 0, 0)
        mock_msg1.id = "msg1"
        mock_msg1.role = "user"
        mock_msg1.text = "Hello"
        
        mock_msg2 = Mock()
        mock_msg2.created_at = datetime(2023, 1, 1, 10, 1, 0)
        mock_msg2.id = "msg2"
        mock_msg2.role = "assistant"
        mock_msg2.text = "Hi there!"
        
        mock_msg3 = Mock()
        mock_msg3.created_at = datetime(2023, 1, 1, 10, 2, 0)
        mock_msg3.id = "msg3"
        mock_msg3.role = "user"
        mock_msg3.text = "How are you?"
        
        mock_conversation.messages = [mock_msg1, mock_msg2, mock_msg3]
        
        # Mock get_conversation_by_id
        with patch.object(storage_service, 'get_conversation_by_id', return_value=mock_conversation):
            # Act
            result = await storage_service.get_conversation_messages(conversation_id, limit)
        
        # Assert
        assert len(result) == 3
        assert result[0].id == "msg1"
        assert result[1].id == "msg2"
        assert result[2].id == "msg3"
    
    @pytest.mark.asyncio
    async def test_get_conversation_messages_with_limit(self, storage_service, mock_db_session):
        """Test retrieval of conversation messages with limit"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        limit = 2
        
        # Mock conversation with 5 messages
        mock_conversation = Mock()
        mock_conversation.id = conversation_id
        
        messages = []
        for i in range(5):
            mock_msg = Mock()
            mock_msg.created_at = datetime(2023, 1, 1, 10, i, 0)
            mock_msg.id = f"msg{i}"
            mock_msg.role = "user" if i % 2 == 0 else "assistant"
            mock_msg.text = f"Message {i}"
            messages.append(mock_msg)
        
        mock_conversation.messages = messages
        
        # Mock get_conversation_by_id
        with patch.object(storage_service, 'get_conversation_by_id', return_value=mock_conversation):
            # Act
            result = await storage_service.get_conversation_messages(conversation_id, limit)
        
        # Assert
        assert len(result) == 2  # Should return only the last 2 messages
        assert result[0].id == "msg3"
        assert result[1].id == "msg4"
    
    @pytest.mark.asyncio
    async def test_get_conversation_messages_conversation_not_found(self, storage_service, mock_db_session):
        """Test retrieval of messages for non-existent conversation"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        
        # Mock get_conversation_by_id to return None
        with patch.object(storage_service, 'get_conversation_by_id', return_value=None):
            # Act
            result = await storage_service.get_conversation_messages(conversation_id)
        
        # Assert
        assert result == []
    
    @pytest.mark.asyncio
    async def test_get_conversation_messages_database_error(self, storage_service, mock_db_session):
        """Test retrieval of messages with database error"""
        # Arrange
        conversation_id = str(uuid.uuid4())
        
        # Mock get_conversation_by_id to raise exception
        with patch.object(storage_service, 'get_conversation_by_id', side_effect=Exception("Database error")):
            # Act & Assert
            with pytest.raises(Exception, match="Database error"):
                await storage_service.get_conversation_messages(conversation_id)
    
    def test_get_documents_success(self, storage_service, mock_db_session):
        """Test successful retrieval of all documents"""
        # Arrange
        mock_doc1 = Mock()
        mock_doc1.id = "doc1"
        mock_doc1.title = "Document 1"
        mock_doc1.filename = "doc1.pdf"
        mock_doc1.chunks = [Mock(), Mock()]  # 2 chunks
        
        mock_doc2 = Mock()
        mock_doc2.id = "doc2"
        mock_doc2.title = "Document 2"
        mock_doc2.filename = "doc2.pdf"
        mock_doc2.chunks = [Mock()]  # 1 chunk
        
        mock_query = Mock()
        mock_query.all.return_value = [mock_doc1, mock_doc2]
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = storage_service.get_documents()
        
        # Assert
        assert len(result) == 2
        assert result[0].id == "doc1"
        assert result[1].id == "doc2"
        
        mock_db_session.query.assert_called_once_with(Document)
        mock_query.all.assert_called_once()
    
    def test_get_documents_empty_result(self, storage_service, mock_db_session):
        """Test retrieval of documents with empty result"""
        # Arrange
        mock_query = Mock()
        mock_query.all.return_value = []
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = storage_service.get_documents()
        
        # Assert
        assert len(result) == 0
        mock_db_session.query.assert_called_once_with(Document)
        mock_query.all.assert_called_once()
    
    def test_get_documents_database_error(self, storage_service, mock_db_session):
        """Test retrieval of documents with database error"""
        # Arrange
        mock_db_session.query.side_effect = Exception("Database error")
        
        # Act & Assert
        with pytest.raises(Exception, match="Database error"):
            storage_service.get_documents()
