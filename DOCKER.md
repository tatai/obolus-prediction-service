# Docker Deployment Guide

## Building the Docker Image

Build the Docker image using the following command:

```bash
docker build -t transaction-ml-service:latest .
```

## Running the Container

### Using Docker directly

Run the container:

```bash
docker run -d \
  --name transaction-ml-service \
  -p 8000:8000 \
  -e LOG_LEVEL=INFO \
  transaction-ml-service:latest
```

## Environment Variables

See [README.md](README.md#configuration) for the full list of available environment variables.

## Health Check

Once the container is running, verify it's healthy:

```bash
curl http://localhost:8000/health
```
