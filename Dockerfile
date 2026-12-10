# Imagem só da API: serve o modelo já treinado em models/model.joblib (não treina).
FROM python:3.14-slim

WORKDIR /app

# Dependências do projeto nas versões exatas do lock (as mesmas do modelo salvo).
COPY requirements.txt requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements-lock.txt

COPY src/ src/
COPY app/ app/
COPY models/model.joblib models/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
