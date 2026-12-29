FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY waferscope/ waferscope/
COPY models/ models/
COPY grafana/ grafana/
COPY --from=web /web/dist web/dist
EXPOSE 8098
CMD ["sh", "-c", "python -m waferscope.seed --if-empty && uvicorn waferscope.server:app --host 0.0.0.0 --port 8098"]
