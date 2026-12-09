# DeShade web app: CPU-only, no PyTorch (about 250 MB image).
#   docker build -t deshade .
#   docker run --rm -p 8000:8000 deshade      -> http://localhost:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY deshade/__init__.py deshade/inference.py deshade/guided_filter.py deshade/
COPY webapp/ webapp/
COPY weights/*.onnx weights/

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
