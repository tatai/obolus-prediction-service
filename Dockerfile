# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies for fasttext
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager
RUN pip install --no-cache-dir uv

# Copy pyproject.toml, uv.lock and README.md first for better caching
COPY pyproject.toml uv.lock README.md ./

# Install dependencies from pyproject.toml
RUN uv pip install --system --no-cache .

# Copy application code
COPY application/ ./application/
COPY config/ ./config/
COPY core/ ./core/
COPY main.py ./

# Copy trained models
#COPY models/ ./models/

# Expose port
EXPOSE 8000

# Set environment variables
ENV HOST=0.0.0.0
ENV PORT=8000
ENV LOG_LEVEL=INFO
ENV RELOAD=False

# Run the application
CMD ["python", "main.py"]



