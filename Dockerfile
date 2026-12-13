FROM node:24-bookworm-slim AS frontend
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
COPY eval/questions.json /eval/questions.json
COPY data/index/semantic/chunks_metadata.json /data/index/semantic/chunks_metadata.json
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
COPY . .
RUN python build_index.py --edition 2025/26
COPY --from=frontend /web/dist ./frontend/dist

EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn api:app --host 0.0.0.0 --port ${PORT:-10000}"]
