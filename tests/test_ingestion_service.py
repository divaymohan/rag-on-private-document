"""
Unit tests for IngestionService
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import io
import PyPDF2
import numpy as np

from app.services.ingestion_service import IngestionService
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import StorageService
from app.db.supabase_vector_store import VectorStore
from fastapi import UploadFile


class TestIngestionService:
    """Test IngestionService functionality"""
    
    @pytest.fixture
    def mock_db_session(self):
        """Mock database session"""
        return Mock()
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service"""
        service = Mock(spec=StorageService)
        service.create_document = Mock()
        service.create_chunk = Mock()
        return service
    
    @pytest.fixture
    def mock_chunking_service(self):
        """Mock chunking service"""
        service = Mock(spec=ChunkingService)
        service.chunk_text = Mock()
        return service
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Mock embedding service"""
        service = Mock(spec=EmbeddingService)
        service.embed_batch = Mock()
        return service
    
    @pytest.fixture
    def mock_vector_store(self):
        """Mock vector store"""
        store = Mock(spec=VectorStore)
        store.upsert = Mock()
        return store
    
    @pytest.fixture
    def ingestion_service(self, mock_db_session, mock_storage_service, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Create IngestionService instance with mocked dependencies"""
        with patch('app.services.ingestion_service.ChunkingService', return_value=mock_chunking_service), \
             patch('app.services.ingestion_service.EmbeddingService', return_value=mock_embedding_service), \
             patch('app.services.ingestion_service.VectorStore', return_value=mock_vector_store):
            service = IngestionService(
                db_session=mock_db_session,
                storage_service=mock_storage_service
            )
            service.chunker = mock_chunking_service
            service.embedder = mock_embedding_service
            service.vector_store = mock_vector_store
            return service
    
    def test_ingestion_service_initialization(self, mock_db_session, mock_storage_service):
        """Test IngestionService initialization"""
        with patch('app.services.ingestion_service.ChunkingService'), \
             patch('app.services.ingestion_service.EmbeddingService'), \
             patch('app.services.ingestion_service.VectorStore'):
            service = IngestionService(
                db_session=mock_db_session,
                storage_service=mock_storage_service
            )
            
            assert service.db == mock_db_session
            assert service.storage == mock_storage_service
    
    def test_ingest_file_success(self, ingestion_service, mock_storage_service, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Test successful file ingestion"""
        # Arrange
        pdf_content = b"fake pdf content"
        pdf_text = "This is a test document with some content about machine learning and artificial intelligence."
        
        # Create mock PDF file
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        # Mock PDF reader
        mock_pdf_reader = Mock()
        mock_page = Mock()
        mock_page.extract_text.return_value = pdf_text
        mock_pdf_reader.pages = [mock_page]
        
        # Mock document creation
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_document.filename = "test.pdf"
        mock_document.title = "test.pdf"
        mock_storage_service.create_document.return_value = mock_document
        
        # Mock chunking
        chunks = [
            "This is a test document with some content about machine learning",
            "and artificial intelligence."
        ]
        mock_chunking_service.chunk_text.return_value = chunks
        
        # Mock embeddings
        embeddings = [
            [0.1] * 1536,
            [0.2] * 1536
        ]
        mock_embedding_service.embed_batch.return_value = embeddings
        
        # Mock chunk creation
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        mock_storage_service.create_chunk.side_effect = [mock_chunk1, mock_chunk2]
        
        # Act
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            result = ingestion_service.ingest_file(mock_file)
        
        # Assert
        assert result == mock_document
        
        # Verify file operations
        mock_file.file.read.assert_called_once()
        mock_file.file.seek.assert_called_once_with(0)
        
        # Verify document creation
        mock_storage_service.create_document.assert_called_once_with(
            title="test.pdf",
            filename="test.pdf",
            source_url=None,
            metadata={"file_type": "pdf", "pages": 1},
            doc_type="pdf"
        )
        
        # Verify chunking
        mock_chunking_service.chunk_text.assert_called_once_with(pdf_text)
        
        # Verify embedding generation
        mock_embedding_service.embed_batch.assert_called_once_with(chunks)
        
        # Verify chunk creation
        assert mock_storage_service.create_chunk.call_count == 2
        
        # Verify vector store operations
        assert mock_vector_store.upsert.call_count == 2
        mock_vector_store.upsert.assert_any_call("chunk1", np.array(embeddings[0], dtype=np.float32))
        mock_vector_store.upsert.assert_any_call("chunk2", np.array(embeddings[1], dtype=np.float32))
    
    def test_ingest_file_multiple_pages(self, ingestion_service, mock_storage_service, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Test file ingestion with multiple pages"""
        # Arrange
        pdf_content = b"fake pdf content"
        
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "multi_page.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        # Mock PDF with multiple pages
        mock_pdf_reader = Mock()
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Page 1 content"
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "Page 2 content"
        mock_pdf_reader.pages = [mock_page1, mock_page2]
        
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_storage_service.create_document.return_value = mock_document
        
        chunks = ["Page 1 content\nPage 2 content"]
        mock_chunking_service.chunk_text.return_value = chunks
        
        embeddings = [[0.1] * 1536]
        mock_embedding_service.embed_batch.return_value = embeddings
        
        mock_chunk = Mock()
        mock_chunk.id = "chunk1"
        mock_storage_service.create_chunk.return_value = mock_chunk
        
        # Act
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            result = ingestion_service.ingest_file(mock_file)
        
        # Assert
        # Verify document created with correct page count
        mock_storage_service.create_document.assert_called_once_with(
            title="multi_page.pdf",
            filename="multi_page.pdf",
            source_url=None,
            metadata={"file_type": "pdf", "pages": 2},
            doc_type="pdf"
        )
    
    def test_ingest_file_pdf_reader_error(self, ingestion_service):
        """Test file ingestion with PDF reader error"""
        # Arrange
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "corrupted.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = b"corrupted content"
        mock_file.file.seek = Mock()
        
        # Act & Assert
        with patch('PyPDF2.PdfReader', side_effect=Exception("PDF read error")):
            with pytest.raises(Exception, match="PDF read error"):
                ingestion_service.ingest_file(mock_file)
    
    def test_ingest_file_chunking_error(self, ingestion_service, mock_storage_service, mock_chunking_service):
        """Test file ingestion with chunking error"""
        # Arrange
        pdf_content = b"fake pdf content"
        
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        mock_pdf_reader = Mock()
        mock_page = Mock()
        mock_page.extract_text.return_value = "Test content"
        mock_pdf_reader.pages = [mock_page]
        
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_storage_service.create_document.return_value = mock_document
        
        mock_chunking_service.chunk_text.side_effect = Exception("Chunking error")
        
        # Act & Assert
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            with pytest.raises(Exception, match="Chunking error"):
                ingestion_service.ingest_file(mock_file)
    
    def test_ingest_file_embedding_error(self, ingestion_service, mock_storage_service, mock_chunking_service, mock_embedding_service):
        """Test file ingestion with embedding error"""
        # Arrange
        pdf_content = b"fake pdf content"
        
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        mock_pdf_reader = Mock()
        mock_page = Mock()
        mock_page.extract_text.return_value = "Test content"
        mock_pdf_reader.pages = [mock_page]
        
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_storage_service.create_document.return_value = mock_document
        
        chunks = ["Test content"]
        mock_chunking_service.chunk_text.return_value = chunks
        
        mock_embedding_service.embed_batch.side_effect = Exception("Embedding error")
        
        # Act & Assert
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            with pytest.raises(Exception, match="Embedding error"):
                ingestion_service.ingest_file(mock_file)
    
    def test_ingest_file_storage_error(self, ingestion_service, mock_storage_service):
        """Test file ingestion with storage error"""
        # Arrange
        pdf_content = b"fake pdf content"
        
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        mock_pdf_reader = Mock()
        mock_page = Mock()
        mock_page.extract_text.return_value = "Test content"
        mock_pdf_reader.pages = [mock_page]
        
        mock_storage_service.create_document.side_effect = Exception("Storage error")
        
        # Act & Assert
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            with pytest.raises(Exception, match="Storage error"):
                ingestion_service.ingest_file(mock_file)
    
    def test_ingest_document_success(self, ingestion_service, mock_db_session, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Test successful document ingestion from file path"""
        # Arrange
        file_path = "/path/to/test.txt"
        file_content = "This is a test document with some content about machine learning and artificial intelligence."
        
        chunks = [
            "This is a test document with some content about machine learning",
            "and artificial intelligence."
        ]
        mock_chunking_service.chunk_text.return_value = chunks
        
        embeddings = [
            [0.1] * 1536,
            [0.2] * 1536
        ]
        mock_embedding_service.embed_batch.return_value = embeddings
        
        # Mock document creation
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_db_session.add = Mock()
        mock_db_session.commit = Mock()
        mock_db_session.refresh = Mock()
        
        # Mock chunk creation
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        
        # Act
        with patch('builtins.open', mock_open(read_data=file_content)):
            result = ingestion_service.ingest_document(file_path)
        
        # Assert
        assert result["document_id"] == "doc1"
        assert result["chunks_stored"] == 2
        
        # Verify database operations
        mock_db_session.add.assert_called()
        mock_db_session.commit.assert_called()
        mock_db_session.refresh.assert_called()
        
        # Verify chunking and embedding
        mock_chunking_service.chunk_text.assert_called_once_with(file_content)
        mock_embedding_service.embed_batch.assert_called_once_with(chunks)
        
        # Verify vector store operations
        assert mock_vector_store.upsert.call_count == 2
    
    def test_ingest_document_file_not_found(self, ingestion_service):
        """Test document ingestion with file not found"""
        # Arrange
        file_path = "/nonexistent/path.txt"
        
        # Act & Assert
        with patch('builtins.open', side_effect=FileNotFoundError("File not found")):
            with pytest.raises(FileNotFoundError, match="File not found"):
                ingestion_service.ingest_document(file_path)
    
    def test_ingest_document_encoding_error(self, ingestion_service):
        """Test document ingestion with encoding error"""
        # Arrange
        file_path = "/path/to/binary_file.bin"
        
        # Act & Assert
        with patch('builtins.open', side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "invalid start byte")):
            with pytest.raises(UnicodeDecodeError):
                ingestion_service.ingest_document(file_path)
    
    def test_chunk_positioning(self, ingestion_service, mock_storage_service, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Test that chunks are created with correct positioning"""
        # Arrange
        pdf_content = b"fake pdf content"
        pdf_text = "This is a test document with some content about machine learning and artificial intelligence."
        
        mock_file = Mock(spec=UploadFile)
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        mock_file.file = Mock()
        mock_file.file.read.return_value = pdf_content
        mock_file.file.seek = Mock()
        
        mock_pdf_reader = Mock()
        mock_page = Mock()
        mock_page.extract_text.return_value = pdf_text
        mock_pdf_reader.pages = [mock_page]
        
        mock_document = Mock()
        mock_document.id = "doc1"
        mock_storage_service.create_document.return_value = mock_document
        
        chunks = [
            "This is a test document with some content about machine learning",
            "and artificial intelligence."
        ]
        mock_chunking_service.chunk_text.return_value = chunks
        
        embeddings = [
            [0.1] * 1536,
            [0.2] * 1536
        ]
        mock_embedding_service.embed_batch.return_value = embeddings
        
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        mock_storage_service.create_chunk.side_effect = [mock_chunk1, mock_chunk2]
        
        # Act
        with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
            ingestion_service.ingest_file(mock_file)
        
        # Assert
        # Verify chunk positioning calls
        create_chunk_calls = mock_storage_service.create_chunk.call_args_list
        
        # First chunk: start_pos=0, end_pos=500
        assert create_chunk_calls[0][1]['start_pos'] == 0
        assert create_chunk_calls[0][1]['end_pos'] == 500
        
        # Second chunk: start_pos=500, end_pos=1000
        assert create_chunk_calls[1][1]['start_pos'] == 500
        assert create_chunk_calls[1][1]['end_pos'] == 1000
        
        # Verify token counts
        assert create_chunk_calls[0][1]['token_count'] == len(chunks[0].split())
        assert create_chunk_calls[1][1]['token_count'] == len(chunks[1].split())


def mock_open(read_data):
    """Helper function to mock file opening"""
    from unittest.mock import mock_open as original_mock_open
    return original_mock_open(read_data=read_data)
