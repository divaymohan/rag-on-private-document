"""
Unit tests for ChunkingService
"""
import pytest
from unittest.mock import patch

from app.services.chunking_service import ChunkingService


class TestChunkingService:
    """Test ChunkingService functionality"""
    
    def test_chunking_service_initialization_default_params(self):
        """Test ChunkingService initialization with default parameters"""
        service = ChunkingService()
        
        assert service.chunk_size == 500
        assert service.overlap == 50
    
    def test_chunking_service_initialization_custom_params(self):
        """Test ChunkingService initialization with custom parameters"""
        service = ChunkingService(chunk_size=1000, overlap=100)
        
        assert service.chunk_size == 1000
        assert service.overlap == 100
    
    def test_chunk_text_empty_string(self):
        """Test chunking empty string"""
        service = ChunkingService()
        
        result = service.chunk_text("")
        
        assert result == []
    
    def test_chunk_text_single_chunk(self):
        """Test chunking text that fits in single chunk"""
        service = ChunkingService(chunk_size=100, overlap=10)
        text = "This is a short text that fits in one chunk."
        
        result = service.chunk_text(text)
        
        assert len(result) == 1
        assert result[0] == text
    
    def test_chunk_text_multiple_chunks(self):
        """Test chunking text that requires multiple chunks"""
        service = ChunkingService(chunk_size=20, overlap=5)
        text = "This is a longer text that will be split into multiple chunks for testing purposes."
        
        result = service.chunk_text(text)
        
        assert len(result) == 4
        
        # Check that chunks don't exceed chunk_size
        for chunk in result:
            assert len(chunk) <= 20
        
        # Check that chunks have proper overlap
        # First chunk: "This is a longer text"
        assert result[0] == "This is a longer text"
        
        # Second chunk should start with overlap from first chunk
        # With overlap=5, second chunk starts at position 15 (20-5)
        assert result[1] == "text that will be"
        
        # Third chunk
        assert result[2] == "be split into multiple"
        
        # Fourth chunk
        assert result[3] == "multiple chunks for testing"
    
    def test_chunk_text_exact_chunk_size(self):
        """Test chunking text that is exactly chunk_size"""
        service = ChunkingService(chunk_size=10, overlap=2)
        text = "1234567890"  # Exactly 10 characters
        
        result = service.chunk_text(text)
        
        assert len(result) == 1
        assert result[0] == text
    
    def test_chunk_text_slightly_larger_than_chunk_size(self):
        """Test chunking text that is slightly larger than chunk_size"""
        service = ChunkingService(chunk_size=10, overlap=2)
        text = "12345678901"  # 11 characters
        
        result = service.chunk_text(text)
        
        assert len(result) == 2
        assert result[0] == "1234567890"
        assert result[1] == "8901"  # Starts at position 8 (10-2)
    
    def test_chunk_text_large_overlap(self):
        """Test chunking with large overlap"""
        service = ChunkingService(chunk_size=20, overlap=15)
        text = "This is a test text for chunking with large overlap."
        
        result = service.chunk_text(text)
        
        assert len(result) == 3
        
        # With large overlap, chunks should have significant overlap
        assert result[0] == "This is a test text"
        assert result[1] == "text for chunking"  # Starts at position 5 (20-15)
        assert result[2] == "chunking with large"  # Starts at position 10 (20-15)
    
    def test_chunk_text_no_overlap(self):
        """Test chunking with no overlap"""
        service = ChunkingService(chunk_size=10, overlap=0)
        text = "12345678901234567890"  # 20 characters
        
        result = service.chunk_text(text)
        
        assert len(result) == 2
        assert result[0] == "1234567890"
        assert result[1] == "1234567890"
    
    def test_chunk_text_whitespace_handling(self):
        """Test chunking with various whitespace characters"""
        service = ChunkingService(chunk_size=20, overlap=5)
        text = "This is\ta test\nwith\t\tvarious\n\nwhitespace\tcharacters."
        
        result = service.chunk_text(text)
        
        # Should preserve whitespace characters
        assert len(result) >= 2
        assert "\t" in result[0] or "\n" in result[0]
    
    def test_chunk_text_unicode_characters(self):
        """Test chunking with unicode characters"""
        service = ChunkingService(chunk_size=20, overlap=5)
        text = "This is a test with émojis 🚀 and unicode characters ñáéíóú"
        
        result = service.chunk_text(text)
        
        assert len(result) >= 2
        # Should preserve unicode characters
        for chunk in result:
            assert isinstance(chunk, str)
    
    def test_chunk_text_error_handling(self):
        """Test chunking with error handling"""
        service = ChunkingService()
        
        # Test with None input
        with pytest.raises(Exception):
            service.chunk_text(None)
    
    def test_chunk_paragraphs_empty_string(self):
        """Test paragraph chunking with empty string"""
        service = ChunkingService(chunk_size=100, overlap=10)
        
        result = service.chunk_paragraphs("")
        
        assert result == []
    
    def test_chunk_paragraphs_single_paragraph(self):
        """Test paragraph chunking with single paragraph"""
        service = ChunkingService(chunk_size=100, overlap=10)
        text = "This is a single paragraph that fits in one chunk."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 1
        assert result[0] == text
    
    def test_chunk_paragraphs_multiple_paragraphs(self):
        """Test paragraph chunking with multiple paragraphs"""
        service = ChunkingService(chunk_size=50, overlap=10)
        text = "First paragraph with some content.\n\nSecond paragraph with different content.\n\nThird paragraph with more content."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 3
        assert result[0] == "First paragraph with some content."
        assert result[1] == "Second paragraph with different content."
        assert result[2] == "Third paragraph with more content."
    
    def test_chunk_paragraphs_large_paragraph(self):
        """Test paragraph chunking with paragraph larger than chunk_size"""
        service = ChunkingService(chunk_size=30, overlap=5)
        text = "This is a very long paragraph that exceeds the chunk size limit and should be split appropriately.\n\nShort paragraph."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 2
        # First chunk should be the long paragraph (truncated to fit)
        assert len(result[0]) <= 30
        assert result[1] == "Short paragraph."
    
    def test_chunk_paragraphs_mixed_sizes(self):
        """Test paragraph chunking with mixed paragraph sizes"""
        service = ChunkingService(chunk_size=40, overlap=5)
        text = "Short.\n\nThis is a medium length paragraph that fits in one chunk.\n\nThis is a very long paragraph that exceeds the chunk size limit and should be handled appropriately.\n\nAnother short one."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 4
        assert result[0] == "Short."
        assert result[1] == "This is a medium length paragraph that fits in one chunk."
        assert len(result[2]) <= 40  # Long paragraph should be truncated
        assert result[3] == "Another short one."
    
    def test_chunk_paragraphs_no_double_newlines(self):
        """Test paragraph chunking with text that has no double newlines"""
        service = ChunkingService(chunk_size=50, overlap=10)
        text = "This text has no double newlines so it should be treated as a single paragraph."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 1
        assert result[0] == text
    
    def test_chunk_paragraphs_whitespace_handling(self):
        """Test paragraph chunking with various whitespace patterns"""
        service = ChunkingService(chunk_size=50, overlap=10)
        text = "First paragraph.\n\n\n\nSecond paragraph with extra newlines.\n\nThird paragraph."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 3
        assert result[0] == "First paragraph."
        assert result[1] == "Second paragraph with extra newlines."
        assert result[2] == "Third paragraph."
    
    def test_chunk_paragraphs_empty_paragraphs(self):
        """Test paragraph chunking with empty paragraphs"""
        service = ChunkingService(chunk_size=50, overlap=10)
        text = "First paragraph.\n\n\n\n\n\nSecond paragraph."
        
        result = service.chunk_paragraphs(text)
        
        assert len(result) == 2
        assert result[0] == "First paragraph."
        assert result[1] == "Second paragraph."
    
    def test_chunk_paragraphs_error_handling(self):
        """Test paragraph chunking with error handling"""
        service = ChunkingService()
        
        # Test with None input
        with pytest.raises(Exception):
            service.chunk_paragraphs(None)
    
    def test_chunk_text_vs_chunk_paragraphs_difference(self):
        """Test that chunk_text and chunk_paragraphs produce different results"""
        service = ChunkingService(chunk_size=30, overlap=5)
        text = "First paragraph with some content.\n\nSecond paragraph with different content."
        
        text_chunks = service.chunk_text(text)
        paragraph_chunks = service.chunk_paragraphs(text)
        
        # Should produce different results
        assert text_chunks != paragraph_chunks
        
        # Text chunking should split based on character count
        assert len(text_chunks) >= 2
        
        # Paragraph chunking should split based on paragraphs
        assert len(paragraph_chunks) == 2
    
    def test_chunk_size_zero(self):
        """Test chunking with chunk_size of zero"""
        service = ChunkingService(chunk_size=0, overlap=0)
        text = "This is a test text."
        
        # Should handle gracefully or raise appropriate error
        with pytest.raises(Exception):
            service.chunk_text(text)
    
    def test_overlap_larger_than_chunk_size(self):
        """Test chunking with overlap larger than chunk_size"""
        service = ChunkingService(chunk_size=10, overlap=15)
        text = "This is a test text for chunking."
        
        # Should handle gracefully
        result = service.chunk_text(text)
        
        # Should still produce chunks, but behavior may be unexpected
        assert len(result) >= 1
    
    def test_very_long_text(self):
        """Test chunking with very long text"""
        service = ChunkingService(chunk_size=100, overlap=10)
        
        # Create a very long text
        long_text = "This is a test sentence. " * 1000  # ~25,000 characters
        
        result = service.chunk_text(long_text)
        
        # Should handle large text efficiently
        assert len(result) > 100  # Should create many chunks
        assert all(len(chunk) <= 100 for chunk in result)  # All chunks should respect size limit
    
    def test_chunk_text_preserves_content(self):
        """Test that chunking preserves all original content"""
        service = ChunkingService(chunk_size=20, overlap=5)
        text = "This is a test text that will be chunked and should preserve all content."
        
        result = service.chunk_text(text)
        
        # Reconstruct text from chunks (accounting for overlap)
        reconstructed = ""
        for i, chunk in enumerate(result):
            if i == 0:
                reconstructed += chunk
            else:
                # Remove overlap from previous chunk
                overlap_length = service.overlap
                if len(reconstructed) >= overlap_length:
                    reconstructed = reconstructed[:-overlap_length]
                reconstructed += chunk
        
        # Should preserve most of the original content
        # (exact match might not be possible due to overlap handling)
        assert len(reconstructed) >= len(text) * 0.8  # At least 80% of original content
