FROM python:3.11-slim
# essentia: decoding, mel spectrograms, tempo, key. onnxruntime: the small
# Essentia models. CPU-only torch + transformers: CLAP and MAEST from Hugging Face.
RUN pip install --no-cache-dir "numpy<2" essentia onnxruntime mutagen==1.47.0 soundfile \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "transformers<5" \
 && find /usr/local/lib/python3.11 -name "__pycache__" -prune -exec rm -rf {} + \
 && find /usr/local/lib/python3.11/site-packages -path "*/tests" -prune -exec rm -rf {} +
# Models are not baked in: mine.ps1 / mine.sh mount the MODELS folder from config.env at
# /models (Essentia ONNX files, see models.txt) and the HF folder at /hf (Hugging Face cache).
ENV LIBRARY=/music OUT=/out PL_BASE=/music/mined-playlists MODELS=/models HF_HOME=/hf \
    HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
WORKDIR /app
ENTRYPOINT ["python", "/app/miner.py"]
