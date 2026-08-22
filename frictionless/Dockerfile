# Frictionless — self-contained image.
#
# What a container is, in one line: the application, its Python version, every
# library, the model weights and the database, sealed into one file that runs
# the same on any machine with Docker. No "works on mine".
#
# Everything is baked in ON PURPOSE. The alternative - downloading weights on
# first run - means the demo depends on the venue's wifi and on Hugging Face
# being reachable. The cost is a large image (~9 GB); the benefit is that it
# runs on a judge's laptop with the network switched off.
#
#   docker build -t frictionless .
#   docker run --rm -p 8000:8000 frictionless
#   open http://127.0.0.1:8000

# ---- stage 1: build the frontend -------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package*.json frontend/
RUN cd frontend && npm ci --no-audit --no-fund
COPY frontend/ frontend/
RUN cd frontend && npm run build          # emits into ../backend/static

# ---- stage 2: the application ----------------------------------------------
FROM python:3.11-slim
WORKDIR /app

# libgomp1 is needed by torch; the rest keeps the layer small.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch transformers pypdf rank_bm25 \
       huggingface_hub joblib scikit-learn rapidocr-onnxruntime pillow numpy

COPY backend/ backend/
COPY configuration/ configuration/
COPY data/curated_cases.json data/demo_extension_cases.json data/
COPY demo_assets/ demo_assets/
COPY scripts/ scripts/
COPY --from=frontend /build/backend/static/ backend/static/

# Bake in the weights, the rule corpus, the trained head and the database, so
# the container needs no network at run time.
ENV HF_HOME=/app/.hf
RUN python scripts/prepare_models.py --skip-frontend

# A key must exist for uploads. Generated at build time so the image is usable
# out of the box; a real deployment injects its own and never uses this one.
RUN python -c "from cryptography.fernet import Fernet; \
    open('.env','a').write('EVIDENCE_ENCRYPTION_KEY='+Fernet.generate_key().decode()+'\n')"

# STRICT by default: the container refuses to start rather than serve a system
# whose models have silently fallen back to stand-ins. That is the whole point
# of shipping it this way.
ENV AI_MODE=strict
EXPOSE 8000

# Fails the container if a model has degraded, so an orchestrator restarts or
# alerts rather than serving something misrepresented.
HEALTHCHECK --interval=30s --timeout=20s --start-period=180s \
  CMD python scripts/prepare_models.py --check || exit 1

WORKDIR /app/backend
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
