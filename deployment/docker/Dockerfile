# Production image for the conbini robot perception + dialog stack
FROM nvcr.io/nvidia/l4t-pytorch:r35.4.1-pth2.1-py3

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY deployment/configs/ ./deployment/configs/

ENV PYTHONPATH=/app/src
CMD ["python", "scripts/detect_live.py"]
