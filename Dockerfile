FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.115.11 \
    uvicorn[standard]==0.34.0 \
    pydantic==2.10.6 \
    httpx==0.28.1 \
    PyYAML==6.0.2

COPY src ./src
COPY configs ./configs

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
