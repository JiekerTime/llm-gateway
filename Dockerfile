FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY llm_gateway/ ./llm_gateway/
COPY data/role_cards/demo-reviewer.yaml ./data/role_cards/demo-reviewer.yaml
COPY config.yaml .

EXPOSE 8525

CMD ["uvicorn", "llm_gateway.app:app", "--host", "0.0.0.0", "--port", "8525"]
