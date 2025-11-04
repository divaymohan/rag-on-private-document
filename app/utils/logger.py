"""
Centralized logging configuration for the RAG Pipeline application.
Provides structured logging with request ID support for tracing requests across services.
"""

import logging
import logging.config
import sys
import uuid
from contextvars import ContextVar
from typing import Optional, Dict, Any
import json
from datetime import datetime

# Context variable to store request ID across the request lifecycle
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)

RESERVED_LOG_KEYS = {
    "name", "msg", "args", "levelname", "levelno",
    "pathname", "filename", "module", "exc_info", "exc_text",
    "stack_info", "lineno", "funcName", "created", "msecs",
    "relativeCreated", "thread", "threadName", "process",
    "processName"
}

class RequestIDFilter(logging.Filter):
    """Filter to add request ID to log records."""
    
    def filter(self, record):
        record.request_id = request_id_var.get() or "no-request-id"
        return True

class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, 'request_id', 'no-request-id'),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
            
        # Add extra fields if present
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname', 
                          'filename', 'module', 'exc_info', 'exc_text', 'stack_info',
                          'lineno', 'funcName', 'created', 'msecs', 'relativeCreated',
                          'thread', 'threadName', 'processName', 'process', 'getMessage',
                          'request_id']:
                log_entry[sanitize_extra_keys(key)] = str(value)
                
        return json.dumps(log_entry, ensure_ascii=False)


def sanitize_extra_keys(key: str) -> str:
    return f"user_{key}" if key in RESERVED_LOG_KEYS else key



def setup_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """
    Setup centralized logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Log format ('json' or 'text')
    """
    
    # Create formatters
    if log_format == "json":
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(request_id)s] - %(message)s'
        )
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(RequestIDFilter())
    
    # Create file handler for errors
    error_handler = logging.FileHandler('logs/error.log')
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    error_handler.addFilter(RequestIDFilter())
    
    # Create file handler for all logs
    file_handler = logging.FileHandler('logs/app.log')
    file_handler.setFormatter(formatter)
    file_handler.addFilter(RequestIDFilter())
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        handlers=[console_handler, file_handler, error_handler],
        force=True
    )
    
    # Set specific loggers
    loggers_config = {
        'app': logging.INFO,
        'uvicorn': logging.INFO,
        'uvicorn.access': logging.INFO,
        'fastapi': logging.INFO,
        'sqlalchemy.engine': logging.WARNING,
        'sqlalchemy.pool': logging.WARNING,
        'openai': logging.WARNING,
    }
    
    for logger_name, level in loggers_config.items():
        logging.getLogger(logger_name).setLevel(level)

def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)

def set_request_id(request_id: Optional[str] = None) -> str:
    """
    Set request ID for the current context.
    
    Args:
        request_id: Optional request ID. If None, generates a new UUID.
        
    Returns:
        The request ID that was set
    """
    if request_id is None:
        request_id = str(uuid.uuid4())
    
    request_id_var.set(request_id)
    return request_id

def get_request_id() -> Optional[str]:
    """
    Get the current request ID.
    
    Returns:
        Current request ID or None if not set
    """
    return request_id_var.get()

def log_function_call(logger: logging.Logger, func_name: str, **kwargs):
    """
    Log function call with parameters.
    
    Args:
        logger: Logger instance
        func_name: Name of the function being called
        **kwargs: Function parameters to log
    """
    params = {k: v for k, v in kwargs.items() if k not in ['self', 'cls']}
    logger.info(f"Calling {func_name}", extra={"function": func_name, "parameters": params})

def log_function_result(logger: logging.Logger, func_name: str, result: Any = None, **kwargs):
    """
    Log function result.
    
    Args:
        logger: Logger instance
        func_name: Name of the function
        result: Function result to log
        **kwargs: Additional context to log
    """
    extra = {"function": func_name, "result_type": type(result).__name__}
    if kwargs:
        extra.update(kwargs)
    
    if result is not None:
        if hasattr(result, '__len__') and not isinstance(result, str):
            extra["result_length"] = len(result)
        elif hasattr(result, 'id'):
            extra["result_id"] = result.id
    
    logger.info(f"Completed {func_name}", extra=extra)

def log_error(logger: logging.Logger, error: Exception, context: Dict[str, Any] = None):
    """
    Log an error with context.
    
    Args:
        logger: Logger instance
        error: Exception to log
        context: Additional context information
    """
    extra = {
        "error_type": type(error).__name__,
        "error_message": str(error)
    }
    if context:
        extra.update(context)
    
    logger.error(f"Error occurred: {error}", extra=extra, exc_info=True)

# Create logs directory if it doesn't exist
import os
os.makedirs('logs', exist_ok=True)

# Initialize logging on module import
setup_logging()
