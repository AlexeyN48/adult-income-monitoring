FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY adult_retraining/ adult_retraining/
COPY configs/ configs/
COPY checks/ checks/
ENTRYPOINT ["python", "-m", "adult_retraining"]
CMD ["--help"]

