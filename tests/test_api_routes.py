"""
Unit tests for API routes
"""
import pytest
from unittest.mock import Mock, AsyncMock, patch
from fastapi.testclient import TestClient
from fastapi import HTTPException
import uuid
from datetime import datetime

from app.api.routes import router
from app.api.models import ChatRequest, ChatMessage, SearchRequest
from app.db.models import Document, Chunk, Conversation, Message


class TestConversationRoutes:
    """Test conversation-related endpoints"""
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service for testing"""
        service = Mock()
        service.create_conversation = AsyncMock()
        return service
    
    @pytest.fixture
    def mock_rag_service(self):
        """Mock RAG service for testing"""
        service = Mock()
        service.ask = AsyncMock()
        return service
    
    @pytest.fixture
    def mock_ingestion_service(self):
        """Mock ingestion service for testing"""
        service = Mock()
        return service
    
    def test_start_conversation_success(self, mock_storage_service):
        """Test successful conversation creation"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_conversation = Mock()
        mock_conversation.id = conv_id
        mock_storage_service.create_conversation.return_value = mock_conversation
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/conversations")
        
        # Assert
        assert response.status_code == 200
        assert response.json()["conversation_id"] == conv_id
        mock_storage_service.create_conversation.assert_called_once()
    
    def test_start_conversation_database_error(self, mock_storage_service):
        """Test conversation creation with database error"""
        # Arrange
        mock_storage_service.create_conversation.side_effect = Exception("Database error")
        
        # Act & Assert
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/conversations")
        
        assert response.status_code == 500
        assert "Database error" in response.json()["detail"]


class TestChatRoutes:
    """Test chat-related endpoints"""
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service for testing"""
        service = Mock()
        service.get_conversation_by_id = AsyncMock()
        service.create_conversation = AsyncMock()
        return service
    
    @pytest.fixture
    def mock_rag_service(self):
        """Mock RAG service for testing"""
        service = Mock()
        service.ask = AsyncMock()
        return service
    
    def test_chat_with_existing_conversation(self, mock_storage_service, mock_rag_service):
        """Test chat with existing conversation ID"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_conversation = Mock()
        mock_conversation.id = conv_id
        mock_storage_service.get_conversation_by_id.return_value = mock_conversation
        
        mock_rag_service.ask.return_value = (
            "Test response",
            [("chunk1", 0.9), ("chunk2", 0.8)],
            Mock(usage=Mock(prompt_tokens=100, completion_tokens=50, total_tokens=150))
        )
        
        chat_request = ChatRequest(
            messages=[ChatMessage(role="user", content="Test question")],
            conversation_id=conv_id
        )
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service), \
             patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/chat", json=chat_request.dict())
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["message"]["content"] == "Test response"
        assert response_data["conversation_id"] == conv_id
        assert len(response_data["sources"]) == 2
        assert response_data["usage"]["total_tokens"] == 150
    
    def test_chat_with_new_conversation(self, mock_storage_service, mock_rag_service):
        """Test chat without conversation ID (creates new conversation)"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_conversation = Mock()
        mock_conversation.id = conv_id
        mock_storage_service.create_conversation.return_value = mock_conversation
        
        mock_rag_service.ask.return_value = (
            "Test response",
            [("chunk1", 0.9)],
            Mock(usage=Mock(prompt_tokens=100, completion_tokens=50, total_tokens=150))
        )
        
        chat_request = ChatRequest(
            messages=[ChatMessage(role="user", content="Test question")]
        )
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service), \
             patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/chat", json=chat_request.dict())
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["conversation_id"] == conv_id
        mock_storage_service.create_conversation.assert_called_once()
    
    def test_chat_conversation_not_found(self, mock_storage_service, mock_rag_service):
        """Test chat with non-existent conversation ID"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_storage_service.get_conversation_by_id.return_value = None
        
        chat_request = ChatRequest(
            messages=[ChatMessage(role="user", content="Test question")],
            conversation_id=conv_id
        )
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service), \
             patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/chat", json=chat_request.dict())
        
        # Assert
        assert response.status_code == 404
        assert "Conversation not found" in response.json()["detail"]
    
    def test_chat_no_user_message(self, mock_storage_service, mock_rag_service):
        """Test chat with no user message in request"""
        # Arrange
        chat_request = ChatRequest(
            messages=[ChatMessage(role="assistant", content="Previous response")]
        )
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service), \
             patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/chat", json=chat_request.dict())
        
        # Assert
        assert response.status_code == 400
        assert "No user message found" in response.json()["detail"]
    
    def test_chat_rag_service_error(self, mock_storage_service, mock_rag_service):
        """Test chat with RAG service error"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_conversation = Mock()
        mock_conversation.id = conv_id
        mock_storage_service.get_conversation_by_id.return_value = mock_conversation
        mock_rag_service.ask.side_effect = Exception("RAG service error")
        
        chat_request = ChatRequest(
            messages=[ChatMessage(role="user", content="Test question")],
            conversation_id=conv_id
        )
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service), \
             patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/chat", json=chat_request.dict())
        
        # Assert
        assert response.status_code == 500
        assert "RAG service error" in response.json()["detail"]


class TestSearchRoutes:
    """Test search-related endpoints"""
    
    @pytest.fixture
    def mock_rag_service(self):
        """Mock RAG service for testing"""
        service = Mock()
        service.retrieve = AsyncMock()
        return service
    
    def test_search_success(self, mock_rag_service):
        """Test successful search"""
        # Arrange
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk1.text = "Test chunk 1"
        mock_chunk1.document_id = "doc1"
        mock_chunk1.start_pos = 0
        mock_chunk1.end_pos = 100
        mock_chunk1.token_count = 20
        
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        mock_chunk2.text = "Test chunk 2"
        mock_chunk2.document_id = "doc1"
        mock_chunk2.start_pos = 100
        mock_chunk2.end_pos = 200
        mock_chunk2.token_count = 25
        
        mock_rag_service.retrieve.return_value = (
            [mock_chunk1, mock_chunk2],
            [("chunk1", 0.9), ("chunk2", 0.8)]
        )
        
        search_request = SearchRequest(query="test query", limit=5)
        
        # Act
        with patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/search", json=search_request.dict())
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["query"] == "test query"
        assert len(response_data["results"]) == 2
        assert response_data["total_found"] == 2
        assert response_data["results"][0]["similarity_score"] == 0.9
        assert response_data["results"][1]["similarity_score"] == 0.8
    
    def test_search_no_results(self, mock_rag_service):
        """Test search with no results"""
        # Arrange
        mock_rag_service.retrieve.return_value = ([], [])
        search_request = SearchRequest(query="nonexistent query", limit=5)
        
        # Act
        with patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/search", json=search_request.dict())
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["query"] == "nonexistent query"
        assert len(response_data["results"]) == 0
        assert response_data["total_found"] == 0
    
    def test_search_service_error(self, mock_rag_service):
        """Test search with service error"""
        # Arrange
        mock_rag_service.retrieve.side_effect = Exception("Search service error")
        search_request = SearchRequest(query="test query", limit=5)
        
        # Act
        with patch('app.api.routes.get_rag_service', return_value=mock_rag_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.post("/search", json=search_request.dict())
        
        # Assert
        assert response.status_code == 500
        assert "Search service error" in response.json()["detail"]


class TestDocumentRoutes:
    """Test document-related endpoints"""
    
    @pytest.fixture
    def mock_ingestion_service(self):
        """Mock ingestion service for testing"""
        service = Mock()
        return service
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service for testing"""
        service = Mock()
        return service
    
    def test_upload_document_success(self, mock_ingestion_service):
        """Test successful document upload"""
        # Arrange
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_document.filename = "test.pdf"
        mock_document.title = "test.pdf"
        mock_ingestion_service.ingest_file.return_value = mock_document
        
        # Act
        with patch('app.api.routes.get_ingestion_service', return_value=mock_ingestion_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            
            # Create a mock file
            files = {"file": ("test.pdf", b"fake pdf content", "application/pdf")}
            response = client.post("/documents/upload", files=files)
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["document_id"] == "doc1"
        assert response_data["filename"] == "test.pdf"
        assert "successfully" in response_data["message"]
    
    def test_upload_document_error(self, mock_ingestion_service):
        """Test document upload with error"""
        # Arrange
        mock_ingestion_service.ingest_file.side_effect = Exception("Upload error")
        
        # Act
        with patch('app.api.routes.get_ingestion_service', return_value=mock_ingestion_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            
            files = {"file": ("test.pdf", b"fake pdf content", "application/pdf")}
            response = client.post("/documents/upload", files=files)
        
        # Assert
        assert response.status_code == 500
        assert "Upload error" in response.json()["detail"]
    
    def test_list_documents_success(self, mock_storage_service):
        """Test successful document listing"""
        # Arrange
        mock_doc1 = Mock()
        mock_doc1.id = "doc1"
        mock_doc1.title = "Document 1"
        mock_doc1.filename = "doc1.pdf"
        mock_doc1.source_url = None
        mock_doc1.created_at = datetime.now()
        mock_doc1.chunks = [Mock(), Mock()]  # 2 chunks
        
        mock_doc2 = Mock()
        mock_doc2.id = "doc2"
        mock_doc2.title = "Document 2"
        mock_doc2.filename = "doc2.pdf"
        mock_doc2.source_url = None
        mock_doc2.created_at = datetime.now()
        mock_doc2.chunks = [Mock()]  # 1 chunk
        
        mock_storage_service.get_documents.return_value = [mock_doc1, mock_doc2]
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.get("/documents")
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert len(response_data) == 2
        assert response_data[0]["id"] == "doc1"
        assert response_data[0]["chunk_count"] == 2
        assert response_data[1]["id"] == "doc2"
        assert response_data[1]["chunk_count"] == 1
    
    def test_list_documents_error(self, mock_storage_service):
        """Test document listing with error"""
        # Arrange
        mock_storage_service.get_documents.side_effect = Exception("Database error")
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.get("/documents")
        
        # Assert
        assert response.status_code == 500
        assert "Database error" in response.json()["detail"]


class TestConversationMessagesRoutes:
    """Test conversation messages endpoints"""
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service for testing"""
        service = Mock()
        service.get_conversation_by_id = Mock()
        return service
    
    def test_get_conversation_messages_success(self, mock_storage_service):
        """Test successful retrieval of conversation messages"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_conversation = Mock()
        mock_conversation.id = conv_id
        
        mock_msg1 = Mock()
        mock_msg1.id = "msg1"
        mock_msg1.role = "user"
        mock_msg1.text = "Hello"
        mock_msg1.retrieved_chunk_ids = []
        mock_msg1.created_at = datetime.now()
        
        mock_msg2 = Mock()
        mock_msg2.id = "msg2"
        mock_msg2.role = "assistant"
        mock_msg2.text = "Hi there!"
        mock_msg2.retrieved_chunk_ids = ["chunk1", "chunk2"]
        mock_msg2.created_at = datetime.now()
        
        mock_conversation.messages = [mock_msg1, mock_msg2]
        mock_storage_service.get_conversation_by_id.return_value = mock_conversation
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.get(f"/conversations/{conv_id}/messages")
        
        # Assert
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["conversation_id"] == conv_id
        assert len(response_data["messages"]) == 2
        assert response_data["messages"][0]["role"] == "user"
        assert response_data["messages"][1]["role"] == "assistant"
        assert len(response_data["messages"][1]["retrieved_chunk_ids"]) == 2
    
    def test_get_conversation_messages_not_found(self, mock_storage_service):
        """Test retrieval of messages for non-existent conversation"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_storage_service.get_conversation_by_id.return_value = None
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.get(f"/conversations/{conv_id}/messages")
        
        # Assert
        assert response.status_code == 404
        assert "Conversation not found" in response.json()["detail"]
    
    def test_get_conversation_messages_error(self, mock_storage_service):
        """Test retrieval of messages with database error"""
        # Arrange
        conv_id = str(uuid.uuid4())
        mock_storage_service.get_conversation_by_id.side_effect = Exception("Database error")
        
        # Act
        with patch('app.api.routes.get_storage_service', return_value=mock_storage_service):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(router)
            client = TestClient(app)
            response = client.get(f"/conversations/{conv_id}/messages")
        
        # Assert
        assert response.status_code == 500
        assert "Database error" in response.json()["detail"]
