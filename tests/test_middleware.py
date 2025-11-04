"""
Unit tests for middleware
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock
import time
import uuid
from fastapi import Request, Response
from starlette.responses import JSONResponse

from app.middleware.logging_middleware import LoggingMiddleware


class TestLoggingMiddleware:
    """Test LoggingMiddleware functionality"""
    
    @pytest.fixture
    def mock_request(self):
        """Mock FastAPI request"""
        request = Mock(spec=Request)
        request.method = "GET"
        request.url.path = "/test"
        request.query_params = Mock()
        request.query_params.__str__ = Mock(return_value="param1=value1")
        request.client = Mock()
        request.client.host = "127.0.0.1"
        request.headers = {"user-agent": "test-agent"}
        return request
    
    @pytest.fixture
    def mock_response(self):
        """Mock FastAPI response"""
        response = Mock(spec=Response)
        response.status_code = 200
        response.headers = {}
        return response
    
    @pytest.fixture
    def middleware(self):
        """Create LoggingMiddleware instance"""
        return LoggingMiddleware(Mock())
    
    @pytest.mark.asyncio
    async def test_middleware_successful_request(self, middleware, mock_request, mock_response):
        """Test middleware with successful request"""
        # Arrange
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]  # start_time, end_time
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result == mock_response
        assert result.headers["X-Request-ID"] is not None
        
        # Verify request ID was set
        mock_set_request_id.assert_called_once()
        
        # Verify logging calls
        assert mock_logger.info.call_count == 2  # Request start and completion
        
        # Verify request start log
        start_call = mock_logger.info.call_args_list[0]
        assert "Request started" in start_call[0][0]
        assert start_call[1]["extra"]["method"] == "GET"
        assert start_call[1]["extra"]["path"] == "/test"
        assert start_call[1]["extra"]["client_ip"] == "127.0.0.1"
        assert start_call[1]["extra"]["user_agent"] == "test-agent"
        
        # Verify request completion log
        completion_call = mock_logger.info.call_args_list[1]
        assert "Request completed" in completion_call[0][0]
        assert completion_call[1]["extra"]["method"] == "GET"
        assert completion_call[1]["extra"]["path"] == "/test"
        assert completion_call[1]["extra"]["status_code"] == 200
        assert completion_call[1]["extra"]["process_time"] == 0.1
        
        # Verify call_next was called
        call_next.assert_called_once_with(mock_request)
    
    @pytest.mark.asyncio
    async def test_middleware_with_existing_request_id(self, middleware, mock_request, mock_response):
        """Test middleware with existing request ID in headers"""
        # Arrange
        existing_request_id = str(uuid.uuid4())
        mock_request.headers = {"X-Request-ID": existing_request_id, "user-agent": "test-agent"}
        
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result.headers["X-Request-ID"] == existing_request_id
        mock_set_request_id.assert_called_once_with(existing_request_id)
    
    @pytest.mark.asyncio
    async def test_middleware_without_existing_request_id(self, middleware, mock_request, mock_response):
        """Test middleware without existing request ID (generates new one)"""
        # Arrange
        mock_request.headers = {"user-agent": "test-agent"}  # No X-Request-ID
        
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time, \
             patch('app.middleware.logging_middleware.uuid.uuid4') as mock_uuid4:
            
            generated_id = str(uuid.uuid4())
            mock_uuid4.return_value = generated_id
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result.headers["X-Request-ID"] == generated_id
        mock_set_request_id.assert_called_once_with(generated_id)
        mock_uuid4.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_middleware_request_error(self, middleware, mock_request):
        """Test middleware with request error"""
        # Arrange
        call_next = AsyncMock(side_effect=Exception("Request error"))
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act & Assert
            with pytest.raises(Exception, match="Request error"):
                await middleware.dispatch(mock_request, call_next)
        
        # Verify error logging
        assert mock_logger.info.call_count == 1  # Only request start
        assert mock_logger.error.call_count == 1  # Request error
        
        # Verify error log
        error_call = mock_logger.error.call_args
        assert "Request failed" in error_call[0][0]
        assert error_call[1]["extra"]["method"] == "GET"
        assert error_call[1]["extra"]["path"] == "/test"
        assert error_call[1]["extra"]["error"] == "Request error"
        assert error_call[1]["extra"]["process_time"] == 0.1
        assert error_call[1]["exc_info"] is True
    
    @pytest.mark.asyncio
    async def test_middleware_without_client_info(self, middleware, mock_response):
        """Test middleware with request without client info"""
        # Arrange
        mock_request = Mock(spec=Request)
        mock_request.method = "POST"
        mock_request.url.path = "/api/test"
        mock_request.query_params = Mock()
        mock_request.query_params.__str__ = Mock(return_value="")
        mock_request.client = None  # No client info
        mock_request.headers = {"user-agent": "test-agent"}
        
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result == mock_response
        
        # Verify client_ip is None in logs
        start_call = mock_logger.info.call_args_list[0]
        assert start_call[1]["extra"]["client_ip"] is None
        assert start_call[1]["extra"]["method"] == "POST"
        assert start_call[1]["extra"]["path"] == "/api/test"
    
    @pytest.mark.asyncio
    async def test_middleware_without_user_agent(self, middleware, mock_request, mock_response):
        """Test middleware with request without user agent"""
        # Arrange
        mock_request.headers = {}  # No user-agent
        
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result == mock_response
        
        # Verify user_agent is None in logs
        start_call = mock_logger.info.call_args_list[0]
        assert start_call[1]["extra"]["user_agent"] is None
    
    @pytest.mark.asyncio
    async def test_middleware_different_http_methods(self, middleware, mock_response):
        """Test middleware with different HTTP methods"""
        methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]
        
        for method in methods:
            # Arrange
            mock_request = Mock(spec=Request)
            mock_request.method = method
            mock_request.url.path = f"/api/{method.lower()}"
            mock_request.query_params = Mock()
            mock_request.query_params.__str__ = Mock(return_value="")
            mock_request.client = Mock()
            mock_request.client.host = "127.0.0.1"
            mock_request.headers = {"user-agent": "test-agent"}
            
            call_next = AsyncMock(return_value=mock_response)
            
            with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
                 patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
                 patch('app.middleware.logging_middleware.time.time') as mock_time:
                
                mock_logger = Mock()
                mock_get_logger.return_value = mock_logger
                mock_time.side_effect = [1000.0, 1000.1]
                
                # Act
                result = await middleware.dispatch(mock_request, call_next)
            
            # Assert
            assert result == mock_response
            
            # Verify method is logged correctly
            start_call = mock_logger.info.call_args_list[0]
            assert start_call[1]["extra"]["method"] == method
            assert start_call[1]["extra"]["path"] == f"/api/{method.lower()}"
    
    @pytest.mark.asyncio
    async def test_middleware_different_status_codes(self, middleware, mock_request):
        """Test middleware with different response status codes"""
        status_codes = [200, 201, 400, 401, 404, 500]
        
        for status_code in status_codes:
            # Arrange
            mock_response = Mock(spec=Response)
            mock_response.status_code = status_code
            mock_response.headers = {}
            
            call_next = AsyncMock(return_value=mock_response)
            
            with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
                 patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
                 patch('app.middleware.logging_middleware.time.time') as mock_time:
                
                mock_logger = Mock()
                mock_get_logger.return_value = mock_logger
                mock_time.side_effect = [1000.0, 1000.1]
                
                # Act
                result = await middleware.dispatch(mock_request, call_next)
            
            # Assert
            assert result == mock_response
            
            # Verify status code is logged correctly
            completion_call = mock_logger.info.call_args_list[1]
            assert completion_call[1]["extra"]["status_code"] == status_code
    
    @pytest.mark.asyncio
    async def test_middleware_processing_time_calculation(self, middleware, mock_request, mock_response):
        """Test middleware processing time calculation"""
        # Arrange
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.5]  # 0.5 second processing time
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result == mock_response
        
        # Verify processing time is calculated correctly
        completion_call = mock_logger.info.call_args_list[1]
        assert completion_call[1]["extra"]["process_time"] == 0.5
    
    @pytest.mark.asyncio
    async def test_middleware_request_id_uniqueness(self, middleware, mock_request, mock_response):
        """Test that request IDs are unique"""
        # Arrange
        call_next = AsyncMock(return_value=mock_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time, \
             patch('app.middleware.logging_middleware.uuid.uuid4') as mock_uuid4:
            
            # Generate different UUIDs for each call
            generated_ids = [str(uuid.uuid4()) for _ in range(3)]
            mock_uuid4.side_effect = generated_ids
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act - Make multiple requests
            results = []
            for _ in range(3):
                result = await middleware.dispatch(mock_request, call_next)
                results.append(result)
        
        # Assert
        assert len(results) == 3
        
        # Verify all request IDs are unique
        request_ids = [result.headers["X-Request-ID"] for result in results]
        assert len(set(request_ids)) == 3  # All unique
        
        # Verify set_request_id was called with unique IDs
        assert mock_set_request_id.call_count == 3
        set_request_id_calls = [call[0][0] for call in mock_set_request_id.call_args_list]
        assert len(set(set_request_id_calls)) == 3  # All unique
    
    @pytest.mark.asyncio
    async def test_middleware_with_json_response(self, middleware, mock_request):
        """Test middleware with JSON response"""
        # Arrange
        json_response = JSONResponse(content={"message": "success"}, status_code=201)
        call_next = AsyncMock(return_value=json_response)
        
        with patch('app.middleware.logging_middleware.set_request_id') as mock_set_request_id, \
             patch('app.middleware.logging_middleware.get_logger') as mock_get_logger, \
             patch('app.middleware.logging_middleware.time.time') as mock_time:
            
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger
            mock_time.side_effect = [1000.0, 1000.1]
            
            # Act
            result = await middleware.dispatch(mock_request, call_next)
        
        # Assert
        assert result == json_response
        assert result.headers["X-Request-ID"] is not None
        
        # Verify status code is logged correctly
        completion_call = mock_logger.info.call_args_list[1]
        assert completion_call[1]["extra"]["status_code"] == 201


