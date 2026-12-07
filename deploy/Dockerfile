FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models \
    PORT=5020

WORKDIR /app

# numpy / fastapi / uvicorn only: no torch, no sklearn, no GPU runtime.
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY deploy/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i ${PIP_INDEX_URL} -r /app/requirements.txt

COPY deploy/linear_np.py deploy/serve.py /app/
COPY models/sentiment/bundle.json models/sentiment/weights.npz models/sentiment/meta.json /app/models/sentiment/
COPY models/topic/bundle.json models/topic/weights.npz models/topic/meta.json /app/models/topic/

EXPOSE 5020

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:5020/health')" || exit 1

CMD ["python", "-m", "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "5020", "--log-level", "warning"]
