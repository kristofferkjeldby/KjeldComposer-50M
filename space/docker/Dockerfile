# KjeldComposer 50M -- the web app as a Docker Space without a graphics card (an
# alternative to the ZeroGPU setup in space/). Build it with the project's files
# (app.py, its modules, frontend/) beside it.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    KJELD_PUBLIC=1
WORKDIR /home/user/app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy safetensors music21 huggingface_hub

# the weights, from the model repository
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('kristofferkjeldby/KjeldComposer-50M', local_dir='checkpoints', allow_patterns=['*.safetensors', '*.json'])"

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
