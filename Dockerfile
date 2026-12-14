FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt && \
    python -m nltk.downloader stopwords

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "gui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]