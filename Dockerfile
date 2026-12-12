FROM python:3.11-slim
# essentia (no TensorFlow): audio decoding, mel spectrograms, tempo and key.
# onnxruntime runs the small pretrained models. Kept lean on purpose.
RUN pip install --no-cache-dir "numpy<2" essentia onnxruntime mutagen==1.47.0 \
 && find /usr/local/lib/python3.11 -name "__pycache__" -prune -exec rm -rf {} + \
 && find /usr/local/lib/python3.11/site-packages -path "*/tests" -prune -exec rm -rf {} +
# Models are not baked in: mine.cmd mounts the MODELS folder from config.cmd at /models (see models.txt).
ENV LIBRARY=/music OUT=/out PL_BASE=/music/mined-playlists MODELS=/models PYTHONUNBUFFERED=1
WORKDIR /app
ENTRYPOINT ["python", "/app/miner.py"]
