FROM python:3.10.11-slim

WORKDIR /app

# Install required system libraries for LightGBM
RUN apt-get update && apt-get install -y \
    libgomp1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip (recommended for modern wheels)
RUN pip install --upgrade pip

COPY new_requirements.txt .
RUN pip install --no-cache-dir --timeout=1000 --retries=50 -r new_requirements.txt

COPY . .

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8003"]