FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install additional dependencies for PDF processing
RUN pip install PyPDF2

# Copy application code
COPY . .

# Create directory for sample data
RUN mkdir -p /app/sample_data

# Copy sample data
COPY sample_data/ /app/sample_data/

# Expose port
EXPOSE 8000

# Set environment variables
ENV PYTHONPATH=/app
ENV DATABASE_URL=sqlite:///./rag.db

# Create startup scripts
COPY docker/init.sh /app/init.sh
COPY docker/init_supabase.py /app/docker/init_supabase.py
RUN chmod +x /app/init.sh /app/docker/init_supabase.py

# Run the application
CMD ["/app/init.sh"]
