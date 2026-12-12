
# syntax=docker/dockerfile:1

FROM python:3.14-slim

# Environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# 1. Install dependencies dari PyPI
RUN pip install -r requirements.txt

# 2. Install / lengkapi dependencies dari wheelhouse
RUN --mount=from=wheelhouse,target=/wheelhouse \
    pip install --find-links=/wheelhouse -r requirements.txt

# Copy source code aplikasi
COPY . .

# Create required directories
RUN mkdir -p /app/staticfiles /app/media

EXPOSE 8000

# Default command
CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--threads", "2", \
     "--timeout", "150"]
