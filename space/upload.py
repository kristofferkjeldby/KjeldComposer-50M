"""Upload the web app to a Hugging Face Space:  python space/upload.py <user>/<space>"""
import sys
from huggingface_hub import HfApi

api, repo = HfApi(), sys.argv[1]
ops = dict(repo_id=repo, repo_type="space")
api.upload_folder(folder_path=".", commit_message="KjeldComposer 50M web app", **ops,
                  allow_patterns=["checkpoint.py", "generate.py", "harmonize.py", "harmony.py", "harmony_diffusion.py",
                                  "melody.py", "model.py", "perform.py", "render.py", "tokenizer.py", "LICENSE",
                                  "frontend/**"])
api.upload_file(path_or_fileobj="app.py", path_in_repo="kjeld_app.py", **ops)      # the ordinary app
for f in ("app.py", "README.md", "requirements.txt"):                               # the ZeroGPU wrapper
    api.upload_file(path_or_fileobj=f"space/{f}", path_in_repo=f, **ops)
