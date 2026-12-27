FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 CRIMECAST_HOME=/data

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU build of torch first, so the requirements do not pull in the CUDA one
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt

COPY crimecast ./crimecast
COPY tests ./tests
COPY Makefile pyproject.toml ./

RUN python -m crimecast --home /data synth --months 36 \
 && python -m crimecast --home /data prepare

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8001/healthz')"
CMD ["python", "-m", "crimecast", "--home", "/data", "serve", "--host", "0.0.0.0"]
