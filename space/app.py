"""
KjeldComposer 50M as a Hugging Face Space on ZeroGPU.

ZeroGPU lends a graphics card for the length of one request, and only to functions
that Gradio calls. So this file wraps the ordinary web app (kjeld_app.py, the
project's app.py) in three layers:

  - the ordinary app runs as it is on an inner port and serves the page, the
    downloads and everything that needs no graphics card;
  - one Gradio function, compose(), does the writing on the graphics card. The
    page calls it through Gradio's browser library (frontend/vendor/gradio-client.js),
    which also passes on the visitor's ZeroGPU quota;
  - a small outer server sends /gradio to Gradio and everything else to the inner app
    (it answers /api/mode itself, which tells the page to use Gradio, and refuses
    /api/generate, /api/tune and /api/theme, which need the graphics card).

All models are loaded when the Space starts: the workers that get the graphics
card are copies of this process, and inherit them.
"""

import json
import os
import threading
import time
import traceback
import urllib.error
import urllib.request

os.environ["KJELD_PUBLIC"] = "1"
os.environ["GRADIO_SSR_MODE"] = "false"      # Gradio's own page renderer would take port 7860

import spaces                      # before torch
import gradio as gr
import uvicorn
from fastapi import FastAPI, Request, Response
from huggingface_hub import snapshot_download

if not os.path.isfile(os.path.join("checkpoints", "composer.safetensors")):
    snapshot_download("kristofferkjeldby/KjeldComposer-50M", local_dir="checkpoints",
                      allow_patterns=["*.safetensors", "*.json"])

import kjeld_app as K              # noqa: E402
import perform                     # noqa: E402

INNER = 8766
COMPOSER = "composer.safetensors"

# every model, now
K.get_model(COMPOSER)
K.get_harmony()
K.get_diffusion()
K.get_ender()
K.get_theme()
K.get_melody()
# the pianist is small and also answers outside compose() (a new interpretation of a
# piece): it stays on the processor
K._pianist = (perform, perform.load(os.path.join(K.CKPT_DIR, "pianist.safetensors"), "cpu"))


def seconds(kind, params):
    """The graphics card time to ask for: twice what it took when measured on the Space
    (a quarter of a second a bar, 3-4 seconds for a tune or a theme)."""
    if kind != "generate":
        return 15
    try:
        p = json.loads(params)
        bars = K.forms().get(p.get("form"), {}).get("bars") or int(p.get("bars", 32))
    except Exception:
        bars = 32
    return int(10 + 0.5 * min(bars, K.MAX_BARS))


@spaces.GPU(duration=seconds)
def compose(kind, params):
    """kind: tune / theme / generate; params: the JSON the ordinary app's API takes.
    Yields JSON: progress ({state, bar, bars}), then {state: done, result}."""
    try:
        p = json.loads(params)
        if kind == "tune":
            yield json.dumps({"state": "done", "result": K.make_tune(p)})
        elif kind == "theme":
            yield json.dumps({"state": "done", "result": K.make_theme(p)})
        elif kind == "generate":
            p["checkpoint"] = COMPOSER
            job = {"state": "loading", "bar": 0, "bars": int(p.get("bars", 32))}
            t = threading.Thread(target=K._run_job, args=(job, p), daemon=True)
            t.start()
            try:
                while t.is_alive():
                    yield json.dumps({k: job[k] for k in ("state", "bar", "bars")})
                    t.join(0.5)
            finally:
                job["cancel"] = True           # the visitor left: stop writing
            yield json.dumps({k: v for k, v in job.items() if k != "cancel"})
        else:
            yield json.dumps({"state": "error", "error": "unknown request"})
    except Exception as e:
        traceback.print_exc()
        yield json.dumps({"state": "error", "error": f"{type(e).__name__}: {e}"})


with gr.Blocks(title="KjeldComposer 50M") as demo:
    kind = gr.Textbox(label="kind")
    params = gr.Textbox(label="params (JSON)")
    out = gr.Textbox(label="result (JSON)")
    gr.Button("compose").click(compose, [kind, params], out, api_name="compose", concurrency_limit=3)

threading.Thread(target=K.ThreadingHTTPServer(("127.0.0.1", INNER), K.Handler).serve_forever, daemon=True).start()

app = FastAPI()


@app.get("/api/mode")
def mode():
    return {"gradio": "/gradio"}


app = gr.mount_gradio_app(app, demo, path="/gradio", ssr_mode=False)


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def inner(path: str, request: Request):
    url = f"http://127.0.0.1:{INNER}/{path}" + (f"?{request.url.query}" if request.url.query else "")
    body = await request.body() if request.method == "POST" else None
    if path in ("api/generate", "api/tune", "api/theme"):        # these need the graphics card
        return Response('{"error": "use the page"}', 400, media_type="application/json")

    def fetch():
        req = urllib.request.Request(url, data=body, method=request.method,
                                     headers={"Content-Type": request.headers.get("content-type", "application/json")})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.status, r.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            return e.read(), e.code, e.headers.get("Content-Type")

    import anyio
    data, code, ctype = await anyio.to_thread.run_sync(fetch)
    return Response(data, code, media_type=ctype, headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
