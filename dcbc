
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

ARG REQUIREMENTS_FILE=requirements.txt
ARG PYTORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu126

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements*.txt ./

RUN pip install -r requirements.txt

# RUN pip install --no-cache-dir --upgrade pip \
#     && if [ "${REQUIREMENTS_FILE}" = "requirements-remote-gpu.txt" ]; then \
#          pip install --no-cache-dir --index-url "${PYTORCH_CUDA_INDEX_URL}" torch; \
#        fi \
#     && pip install --no-cache-dir -r ${REQUIREMENTS_FILE} \
#     && pip install --no-cache-dir gunicorn

COPY . .

RUN mkdir -p /app/staticfiles /app/media

EXPOSE 8000

CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--threads", "2", \
     "--timeout", "150"]
