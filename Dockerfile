FROM python:3.11-slim

WORKDIR /app

# Non-root user
RUN useradd -m -u 1001 mlops && chown mlops /app
USER mlops

COPY --chown=mlops requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=mlops . .
RUN pip install --no-cache-dir --user -e .

CMD ["dvc", "repro"]
