# syntax=docker/dockerfile:1

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Tahap 1: Install semua dependency kecuali torch dan chidori-gpu
RUN grep -viE '^[[:space:]]*(torch|chidori-gpu)([<=>~!;[:space:]]|$)' requirements.txt \
    > /tmp/requirements-base.txt \
    && pip install -r /tmp/requirements-base.txt

# Tahap 2: Install torch dan chidori-gpu dari wheelhouse
RUN --mount=from=wheelhouse,target=/wheelhouse \
    pip install --no-index --find-links=/wheelhouse \
    torch==2.14.1 chidori-gpu==0.1.5

# Copy source code
COPY . .

RUN mkdir -p /app/staticfiles /app/media

EXPOSE 8000

CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--threads", "2", \
     "--timeout", "150"]