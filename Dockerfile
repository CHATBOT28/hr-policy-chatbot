FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build vector DB at startup
RUN python rebuild_db.py

EXPOSE 7860

CMD ["python", "app.py"]