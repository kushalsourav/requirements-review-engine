FROM python:3.12-slim
WORKDIR /app
COPY worker/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY worker/ ./
COPY samples/ /samples/
COPY evals/ /evals/
COPY VERSION ./VERSION
CMD ["python", "main.py"]
