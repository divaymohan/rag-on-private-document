"""
Pytest configuration and shared fixtures for RAG pipeline tests
"""
import pytest
import os
import tempfile
from unittest.mock import Mock, AsyncMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from app.db.base import Base
from app.db.models import Document, Chunk, Conversation, Message, Metadata
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import StorageService
from app.services.rag_service import RAGService
from app.services.ingestion_service import IngestionService
from app.services.chunking_service import ChunkingService
from app.db.supabase_vector_store import VectorStore


@pytest.fixture(scope="session")
def test_db_engine():
    """Create test database engine"""
    # Use in-memory SQLite for testing
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="function")
def test_db_session(test_db_engine):
    """Create test database session"""
    Session = sessionmaker(bind=test_db_engine)
    session = Session()
    yield session
    session.close()


@pytest.fixture
def mock_embedding_service():
    """Mock embedding service for testing"""
    service = Mock(spec=EmbeddingService)
    service.embed = Mock(return_value=[[0.1] * 1536])
    service.embed_batch = Mock(return_value=[[0.1] * 1536])
    service.embed_query = Mock(return_value=[0.1] * 1536)
    service.embed_with_metadata = Mock(return_value=[{"embedding": [0.1] * 1536}])
    return service


@pytest.fixture
def mock_storage_service():
    """Mock storage service for testing"""
    service = Mock(spec=StorageService)
    service.create_document = Mock()
    service.create_chunk = Mock()
    service.create_conversation = AsyncMock()
    service.create_message = AsyncMock()
    service.get_conversation_by_id = AsyncMock()
    service.get_conversation_messages = AsyncMock()
    service.get_chunks_by_ids = Mock()
    service.get_documents = Mock()
    return service


@pytest.fixture
def mock_rag_service():
    """Mock RAG service for testing"""
    service = Mock(spec=RAGService)
    service.retrieve = AsyncMock()
    service.generate_answer = AsyncMock()
    service.ask = AsyncMock()
    return service


@pytest.fixture
def mock_ingestion_service():
    """Mock ingestion service for testing"""
    service = Mock(spec=IngestionService)
    service.ingest_file = Mock()
    service.ingest_document = Mock()
    return service


@pytest.fixture
def mock_chunking_service():
    """Mock chunking service for testing"""
    service = Mock(spec=ChunkingService)
    service.chunk_text = Mock(return_value=["chunk1", "chunk2"])
    service.chunk_paragraphs = Mock(return_value=["paragraph1", "paragraph2"])
    return service


@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing"""
    store = Mock(spec=VectorStore)
    store.upsert = Mock()
    store.similarity_search = Mock(return_value=[("chunk1", 0.9), ("chunk2", 0.8)])
    store.get_chunk_by_id = Mock()
    store.delete_vector = Mock()
    store.get_vector_count = Mock(return_value=10)
    return store


@pytest.fixture
def sample_document():
    """Sample document for testing"""
    return Document(
        id="doc123",
        title="Test Document",
        filename="test.pdf",
        source_url="https://example.com/test.pdf",
        type="pdf",
        doc_metadata={"pages": 10, "file_size": 1024}
    )


@pytest.fixture
def sample_chunk():
    """Sample chunk for testing"""
    return Chunk(
        id="chunk123",
        document_id="doc123",
        index=0,
        text="This is a test chunk with some content about machine learning.",
        start_pos=0,
        end_pos=100,
        token_count=15
    )


@pytest.fixture
def sample_conversation():
    """Sample conversation for testing"""
    return Conversation(
        id="conv123",
        title="Test Conversation",
        doc_metadata={"user_id": "user123"}
    )


@pytest.fixture
def sample_message():
    """Sample message for testing"""
    return Message(
        id="msg123",
        conversation_id="conv123",
        role="user",
        text="Hello, how are you?",
        retrieved_chunk_ids=["chunk1", "chunk2"]
    )


@pytest.fixture
def sample_embedding_vector():
    """Sample embedding vector for testing"""
    import numpy as np
    return np.array([0.1] * 1536, dtype=np.float32)


@pytest.fixture
def sample_text():
    """Sample text for testing"""
    return "This is a sample text for testing purposes. It contains multiple sentences and should be suitable for chunking and embedding operations."


@pytest.fixture
def sample_pdf_content():
    """Sample PDF content for testing"""
    return b"fake pdf content for testing"


@pytest.fixture
def temp_file():
    """Temporary file for testing"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"Test file content")
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    try:
        os.unlink(temp_path)
    except OSError:
        pass


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response for testing"""
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = "This is a test response from OpenAI."
    response.usage = Mock()
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 50
    response.usage.total_tokens = 150
    return response


@pytest.fixture
def mock_openai_embedding_response():
    """Mock OpenAI embedding response for testing"""
    response = Mock()
    response.data = [Mock(embedding=[0.1] * 1536)]
    return response


@pytest.fixture
def test_client():
    """FastAPI test client"""
    from app.main import app
    return TestClient(app)


@pytest.fixture
def mock_db_session():
    """Mock database session for testing"""
    session = Mock()
    session.add = Mock()
    session.commit = Mock()
    session.refresh = Mock()
    session.query = Mock()
    session.execute = Mock()
    session.rollback = Mock()
    return session


@pytest.fixture
def mock_request():
    """Mock FastAPI request for testing"""
    request = Mock()
    request.method = "GET"
    request.url.path = "/test"
    request.query_params = Mock()
    request.query_params.__str__ = Mock(return_value="param1=value1")
    request.client = Mock()
    request.client.host = "127.0.0.1"
    request.headers = {"user-agent": "test-agent"}
    return request


@pytest.fixture
def mock_response():
    """Mock FastAPI response for testing"""
    response = Mock()
    response.status_code = 200
    response.headers = {}
    return response


# Pytest configuration
def pytest_configure(config):
    """Configure pytest"""
    # Add custom markers
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "integration: mark test as an integration test")
    config.addinivalue_line("markers", "slow: mark test as slow running")


def pytest_collection_modifyitems(config, items):
    """Modify test collection"""
    # Add markers based on test names
    for item in items:
        if "test_" in item.name:
            item.add_marker(pytest.mark.unit)
        
        if "integration" in item.name:
            item.add_marker(pytest.mark.integration)
        
        if "slow" in item.name:
            item.add_marker(pytest.mark.slow)


# Test data fixtures
@pytest.fixture
def sample_chat_messages():
    """Sample chat messages for testing"""
    from app.api.models import ChatMessage
    return [
        ChatMessage(role="user", content="What is machine learning?"),
        ChatMessage(role="assistant", content="Machine learning is a subset of artificial intelligence."),
        ChatMessage(role="user", content="Can you explain more?")
    ]


@pytest.fixture
def sample_search_results():
    """Sample search results for testing"""
    from app.api.models import DocumentChunk
    return [
        DocumentChunk(
            chunk_id="chunk1",
            text="Machine learning is a subset of AI",
            metadata={"document_id": "doc1", "page": 1},
            similarity_score=0.95
        ),
        DocumentChunk(
            chunk_id="chunk2",
            text="Deep learning is a subset of machine learning",
            metadata={"document_id": "doc1", "page": 2},
            similarity_score=0.87
        )
    ]


@pytest.fixture
def sample_upload_file():
    """Sample upload file for testing"""
    from fastapi import UploadFile
    import io
    
    file_content = b"fake pdf content"
    file_obj = io.BytesIO(file_content)
    
    return UploadFile(
        filename="test.pdf",
        file=file_obj,
        content_type="application/pdf"
    )


# Environment setup
@pytest.fixture(autouse=True)
def setup_test_env():
    """Setup test environment"""
    # Set test environment variables
    os.environ["TESTING"] = "true"
    os.environ["OPENAI_API_KEY"] = "test-api-key"
    
    yield
    
    # Cleanup
    if "TESTING" in os.environ:
        del os.environ["TESTING"]
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]


