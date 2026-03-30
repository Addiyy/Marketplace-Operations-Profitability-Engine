# Use a lightweight Python base image
FROM python:3.12-slim

# Set environment variables
# Prevent Python from writing .pyc files and ensure output is sent directly to terminal
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Set work directory
WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
# .dockerignore handles excluding unnecessary files
COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/
COPY config.yaml .

# Create a non-root user for security
RUN adduser --disabled-password --gecos "" plexeuser && \
    chown -R plexeuser:plexeuser /app
USER plexeuser

# Expose the API port
EXPOSE 8000

# Command to run the application
# Using uvicorn directly
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
