FROM node:22-bookworm-slim AS frontend
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt
COPY policyqa ./policyqa
COPY api ./api
COPY configs ./configs
COPY data/corpus ./data/corpus
COPY --from=frontend /web/dist ./web/dist
RUN useradd --create-home assistant && mkdir -p data/index && chown -R assistant:assistant /app
USER assistant
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
