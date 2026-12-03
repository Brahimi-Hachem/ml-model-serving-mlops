FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
RUN useradd --create-home app && chown -R app /app
USER app
# The model is NOT baked in: mount it at /models/model (see README).
ENV MODEL_URI=/models/model
EXPOSE 8000
CMD ["uvicorn", "mlops_serving.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
