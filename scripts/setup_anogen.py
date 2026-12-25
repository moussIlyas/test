"""Installe l'environnement AnoGen séparé (hors requirements.txt du projet).

    python scripts/setup_anogen.py

Étapes :
  1. clone https://github.com/gaobb/AnoGen dans external/AnoGen/ ;
  2. crée external/AnoGen/.venv avec Python 3.8 (ou utilise ANOGEN_PYTHON) ;
  3. installe les dépendances legacy (anogen/requirements-anogen.txt) ;
  4. télécharge le base checkpoint CompVis LDM txt2img-f8-large (~4 Go).

Sur un serveur sans python3.8 système, créer d'abord un Python 3.8 avec conda/uv :
    conda create -n anogen python=3.8 -y && conda activate anogen
    # ou : uv python install 3.8 && uv venv --python 3.8 external/AnoGen/.venv
    ANOGEN_PYTHON=$(which python) python scripts/setup_anogen.py --no-venv

Surcharges : ANOGEN_ROOT, ANOGEN_PYTHON, ANOGEN_TORCH_INDEX.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/gaobb/AnoGen.git"
CKPT_URL = "https://ommer-lab.com/files/latent-diffusion/nitro/txt2img-f8-large/model.ckpt"


def find_py38() -> str | None:
    for cand in ("python3.8", "python38"):
        p = shutil.which(cand)
        if p:
            return p
    if shutil.which("uv"):
        r = subprocess.run(["uv", "python", "find", "3.8"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    if sys.platform == "win32" and shutil.which("py"):
        r = subprocess.run(["py", "-3.8", "-c", "import sys; print(sys.executable)"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    return None


def install_deps(py: str) -> None:
    idx = os.environ.get("ANOGEN_TORCH_INDEX", "https://download.pytorch.org/whl/cu117")
    req = ROOT / "anogen" / "requirements-anogen.txt"
    print(f"Installation des dépendances legacy dans {py} ({req})", flush=True)
    subprocess.run([py, "-m", "pip", "install", "--upgrade", "pip<25"], check=True)
    subprocess.run([py, "-m", "pip", "install", "-r", str(req),
                    "--extra-index-url", idx], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-clone", action="store_true")
    ap.add_argument("--no-venv", action="store_true")
    ap.add_argument("--no-deps", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    a = ap.parse_args()

    diff = Path(os.environ.get("ANOGEN_ROOT", str(ROOT / "external" / "AnoGen" / "DIFFUSION")))
    repo = diff.parent

    if not a.no_clone and not (diff / "main.py").exists():
        print(f"Clonage AnoGen -> {repo}", flush=True)
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo)], check=True)

    py = os.environ.get("ANOGEN_PYTHON")
    if not a.no_venv and not py:
        venv = repo / ".venv"
        exe = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not exe.exists():
            base = find_py38()
            if not base:
                raise SystemExit("Python 3.8 introuvable (requis par AnoGen). Installer Python 3.8 "
                                 "(conda/uv) puis relancer, ou définir ANOGEN_PYTHON vers un "
                                 "environnement 3.8 existant avec --no-venv.")
            print(f"Création du venv {venv} avec {base}", flush=True)
            subprocess.run([base, "-m", "venv", str(venv)], check=True)
        py = str(exe)
    py = py or sys.executable

    if not a.no_deps:
        install_deps(py)

    ckpt = diff / "models" / "ldm" / "text2img-large" / "model.ckpt"
    if not a.no_ckpt and not ckpt.exists():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement du checkpoint LDM ({CKPT_URL}) -> {ckpt}", flush=True)
        urllib.request.urlretrieve(CKPT_URL, str(ckpt))

    print("\nVérification :", flush=True)
    subprocess.run([py, "-c", "import sys, torch, pytorch_lightning, transformers, ldm; "
                             "print(sys.version.split()[0], 'torch', torch.__version__, "
                             "'pl', pytorch_lightning.__version__)"],
                   cwd=diff, env=dict(os.environ, PYTHONPATH=str(diff)), check=True)
    print(f"AnoGen prêt : {diff}\nTest rapide : ANOGEN_PYTHON={py} python src/generate.py "
          f"--train-embeddings --categories cable --seeds 42 --n 4", flush=True)


if __name__ == "__main__":
    main()
