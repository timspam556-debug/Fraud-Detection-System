FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-boosters.txt ./
RUN pip install --no-cache-dir -r requirements.txt catboost==1.2.10
COPY fraud/ fraud/
RUN useradd --system app
USER app
ENV HOST=0.0.0.0 PORT=8080
EXPOSE 8080
CMD ["python","-m","fraud.api"]
