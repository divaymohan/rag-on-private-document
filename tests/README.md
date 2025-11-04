# RAG Pipeline Test Suite

This directory contains comprehensive unit tests for the RAG (Retrieval-Augmented Generation) pipeline. The test suite covers all major components of the system including API routes, services, models, database operations, and middleware.

## Test Structure

### Test Files

- **`test_api_routes.py`** - Tests for FastAPI endpoints (chat, search, upload, conversations)
- **`test_rag_service.py`** - Tests for RAG service (retrieve, generate_answer, ask methods)
- **`test_ingestion_service.py`** - Tests for document ingestion service
- **`test_storage_service.py`** - Tests for database storage operations
- **`test_chunking_service.py`** - Tests for text chunking functionality
- **`test_embedding_service.py`** - Tests for embedding generation
- **`test_models.py`** - Tests for Pydantic model validation
- **`test_database_models.py`** - Tests for SQLAlchemy database models
- **`test_vector_store.py`** - Tests for vector store operations
- **`test_middleware.py`** - Tests for logging middleware
- **`test_dependencies.py`** - Tests for dependency injection
- **`test_rag_pipeline.py`** - Integration tests and end-to-end workflows
- **`conftest.py`** - Shared fixtures and test configuration

### Test Categories

The tests are organized into several categories using pytest markers:

- **`unit`** - Unit tests for individual components
- **`integration`** - Integration tests between components
- **`api`** - API endpoint tests
- **`service`** - Service layer tests
- **`model`** - Model validation tests
- **`database`** - Database operation tests
- **`vector`** - Vector store tests
- **`middleware`** - Middleware tests
- **`dependencies`** - Dependency injection tests
- **`slow`** - Slow-running tests

## Running Tests

### Prerequisites

Make sure you have the required dependencies installed:

```bash
pip install pytest pytest-asyncio pytest-mock
```

### Basic Test Execution

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_api_routes.py

# Run specific test class
pytest tests/test_rag_service.py::TestRAGService

# Run specific test method
pytest tests/test_rag_service.py::TestRAGService::test_retrieve_success
```

### Using the Test Runner Script

The `run_tests.py` script provides convenient options for running different types of tests:

```bash
# Run all tests
python run_tests.py

# Run unit tests only
python run_tests.py --type unit

# Run integration tests
python run_tests.py --type integration

# Run API tests
python run_tests.py --type api

# Run service tests
python run_tests.py --type service

# Run with coverage
python run_tests.py --coverage

# Run with verbose output
python run_tests.py --verbose

# Run specific test file
python run_tests.py --file test_api_routes.py
```

### Test Markers

You can run tests by category using pytest markers:

```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration

# Run only API tests
pytest -m api

# Run only service tests
pytest -m service

# Run only model tests
pytest -m model

# Run only database tests
pytest -m database

# Run only vector store tests
pytest -m vector

# Run only middleware tests
pytest -m middleware

# Run only dependency injection tests
pytest -m dependencies

# Run fast tests (exclude slow tests)
pytest -m "not slow"

# Run slow tests only
pytest -m slow
```

## Test Coverage

To run tests with coverage reporting:

```bash
# Install coverage tools
pip install pytest-cov

# Run tests with coverage
pytest --cov=app --cov-report=html --cov-report=term-missing

# Or use the test runner
python run_tests.py --coverage
```

Coverage reports will be generated in HTML format in the `htmlcov/` directory.

## Test Fixtures

The test suite includes comprehensive fixtures in `conftest.py`:

### Database Fixtures

- `test_db_engine` - In-memory SQLite database engine
- `test_db_session` - Database session for testing
- `mock_db_session` - Mock database session

### Service Fixtures

- `mock_embedding_service` - Mock embedding service
- `mock_storage_service` - Mock storage service
- `mock_rag_service` - Mock RAG service
- `mock_ingestion_service` - Mock ingestion service
- `mock_chunking_service` - Mock chunking service
- `mock_vector_store` - Mock vector store

### Data Fixtures

- `sample_document` - Sample document for testing
- `sample_chunk` - Sample chunk for testing
- `sample_conversation` - Sample conversation for testing
- `sample_message` - Sample message for testing
- `sample_embedding_vector` - Sample embedding vector
- `sample_text` - Sample text for testing
- `sample_pdf_content` - Sample PDF content

### API Fixtures

- `test_client` - FastAPI test client
- `mock_request` - Mock HTTP request
- `mock_response` - Mock HTTP response
- `sample_chat_messages` - Sample chat messages
- `sample_search_results` - Sample search results
- `sample_upload_file` - Sample upload file

## Test Patterns

### Unit Tests

Unit tests focus on testing individual components in isolation:

```python
def test_chunking_service_chunk_text():
    """Test chunking service with various text inputs"""
    service = ChunkingService(chunk_size=100, overlap=10)
    text = "This is a test text for chunking."
    
    result = service.chunk_text(text)
    
    assert len(result) > 0
    assert all(len(chunk) <= 100 for chunk in result)
```

### Integration Tests

Integration tests verify that components work together correctly:

```python
@pytest.mark.asyncio
async def test_rag_service_with_storage_service():
    """Test RAG service integration with storage service"""
    # Setup mocks and test integration
    pass
```

### Mock Usage

Tests use extensive mocking to isolate components and avoid external dependencies:

```python
@patch('app.services.embedding_service.openai')
def test_embedding_service_success(mock_openai):
    """Test embedding service with mocked OpenAI API"""
    mock_openai.embeddings.create.return_value = mock_response
    service = EmbeddingService(api_key="test-key")
    
    result = service.embed_batch(["test text"])
    
    assert len(result) == 1
    assert len(result[0]) == 1536
```

## Error Handling Tests

The test suite includes comprehensive error handling tests:

- API errors (404, 500, validation errors)
- Database errors (connection failures, constraint violations)
- Service errors (API failures, processing errors)
- Network errors (timeouts, connection issues)

## Performance Tests

Performance tests verify that the system can handle:

- Large text documents
- Batch processing operations
- High-volume vector operations
- Concurrent requests

## Continuous Integration

The test suite is designed to work with CI/CD pipelines:

- All tests can run in parallel
- Tests are deterministic and don't depend on external services
- Comprehensive error reporting
- Coverage reporting for code quality metrics

## Debugging Tests

To debug failing tests:

```bash
# Run with detailed output
pytest -vv --tb=long

# Run specific test with debugging
pytest -vv --tb=long tests/test_rag_service.py::TestRAGService::test_retrieve_success

# Run with logging
pytest --log-cli-level=DEBUG

# Run with pdb debugger
pytest --pdb
```

## Adding New Tests

When adding new tests:

1. Follow the existing naming conventions
2. Use appropriate fixtures from `conftest.py`
3. Add proper docstrings explaining what the test does
4. Use appropriate pytest markers
5. Include both positive and negative test cases
6. Mock external dependencies
7. Test error conditions

## Test Data

Test data is kept minimal and focused:

- Use realistic but simple test data
- Avoid large files or complex documents
- Use consistent naming conventions
- Clean up test data after tests complete

## Best Practices

1. **Isolation**: Each test should be independent
2. **Deterministic**: Tests should produce consistent results
3. **Fast**: Tests should run quickly
4. **Clear**: Test names and docstrings should be descriptive
5. **Comprehensive**: Cover both happy path and error cases
6. **Maintainable**: Tests should be easy to understand and modify
