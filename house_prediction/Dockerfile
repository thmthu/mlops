# Multi-stage build for optimized image
FROM mirror.gcr.io/library/python:3.9-slim AS builder

# Set working directory
WORKDIR /build

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir --user -r requirements.txt

# Final stage
FROM mirror.gcr.io/library/python:3.9-slim

# Set working directory
WORKDIR /pipeline

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# Copy source code
COPY src ./src

# Add local packages to PATH
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/pipeline:$PYTHONPATH

# Default command
ENTRYPOINT ["bash"]
