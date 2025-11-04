from typing import List

from app.utils.logger import get_logger, log_function_call, log_function_result, log_error


class ChunkingService:
    """Service for splitting text into chunks for contract PDFs."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """Initialize the chunking service."""
        self.logger = get_logger(__name__)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.logger.info("ChunkingService initialized", extra={
            "chunk_size": chunk_size,
            "overlap": overlap
        })

    # ---------------- Fixed-length chunking ----------------
    def chunk_text(self, text: str) -> List[str]:
        """Split text into fixed-length chunks with overlap."""
        log_function_call(self.logger, "chunk_text", text_length=len(text))
        
        try:
            chunks = []
            start = 0
            while start < len(text):
                end = start + self.chunk_size
                chunks.append(text[start:end])
                start += self.chunk_size - self.overlap
            
            log_function_result(self.logger, "chunk_text", result=chunks, 
                              chunks_count=len(chunks))
            return chunks
            
        except Exception as e:
            log_error(self.logger, e, {"text_length": len(text)})
            raise

    # ---------------- Paragraph-based / Recursive Chunking ----------------
    def chunk_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraph-based chunks with overlap."""
        log_function_call(self.logger, "chunk_paragraphs", text_length=len(text))
        
        try:
            paragraphs = text.split("\n\n")  # assuming paragraphs are separated by 2 line breaks
            chunks = []
            current_chunk = ""
            for para in paragraphs:
                if len(current_chunk) + len(para) <= self.chunk_size:
                    current_chunk += "\n\n" + para
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = para
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            log_function_result(self.logger, "chunk_paragraphs", result=chunks, 
                              chunks_count=len(chunks), paragraphs_count=len(paragraphs))
            return chunks
            
        except Exception as e:
            log_error(self.logger, e, {"text_length": len(text)})
            raise

