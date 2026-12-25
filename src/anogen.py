"""Pont entre le protocole du projet et AnoGen (Gao et al., ECCV 2024).

AnoGen repose sur le CompVis LDM (`ldm`) et une ancienne pile Python (3.8 /
torch 1.x / pytorch-lightning 1.5). Il est donc exécuté dans un environnement
séparé, en sous-processus, via deux scripts :

* `DIFFUSION/main.py` (textual inversion) : apprend un embedding par type de
  défaut CONNU à partir des K=3 vrais défauts de `configs/splits.json` ;
* `anogen/scripts/anogen_batch.py` : échantillonne tous les (image normale,
  masque) d'une catégorie en chargeant le modèle et l'embedding une seule fois.

Aucune image de test ni aucun type rare n'est utilisé ici.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.common import CFG, ROOT, get_splits, real_train_samples

G = CFG["generator"]
CACHE = ROOT / "cache" / "anogen"


# --------------------------------------------------------------------------
# Environnement AnoGen
# --------------------------------------------------------------------------
def anogen_root() -> Path:
    """Dossier `DIFFUSION` du dépôt AnoGen (surchargeable par ANOGEN_ROOT)."""
    raw = os.environ.get("ANOGEN_ROOT") or G.get("anogen_root", "external/AnoGen/DIFFUSION")
    p = Path(raw).expanduser()
    return p if p.is_absolute() else ROOT / p


def anogen_python() -> str:
    """Interpréteur Python de l'environnement legacy AnoGen."""
    raw = os.environ.get("ANOGEN_PYTHON") or G.get("python")
    if raw:
        return str(Path(raw).expanduser())
    root = anogen_root().parent
    for cand in (root / ".venv" / "Scripts" / "python.exe",
                 root / ".venv" / "bin" / "python",
                 root / "venv" / "Scripts" / "python.exe",
                 root / "venv" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    return sys.executable


def ckpt_path() -> Path:
    raw = G.get("ckpt_path", "models/ldm/text2img-large/model.ckpt")
    p = Path(raw).expanduser()
    return p if p.is_absolute() else anogen_root() / p


def check_setup() -> None:
    root = anogen_root()
    missing = []
    if not (root / "main.py").exists():
        missing.append(f"{root / 'main.py'} (dépôt AnoGen)")
    if not (root / G["eval_config"]).exists():
        missing.append(f"{root / G['eval_config']} (config LDM)")
    if not (root / G["finetune_config"]).exists():
        missing.append(f"{root / G['finetune_config']} (config LDM)")
    if not ckpt_path().exists():
        missing.append(f"{ckpt_path()} (base LDM txt2img-large)")
    if not (ROOT / "anogen" / "scripts" / "anogen_batch.py").exists():
        missing.append(f"{ROOT / 'anogen' / 'scripts' / 'anogen_batch.py'} (script du projet)")
    if missing:
        raise FileNotFoundError(
            "Environnement AnoGen incomplet :\n  - " + "\n  - ".join(missing)
            + "\nLancer : python scripts/setup_anogen.py"
        )


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(anogen_root()) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _run(cmd: list[str], log: Path | None = None) -> None:
    """Exécute une commande AnoGen depuis `DIFFUSION`, en journalisant la sortie."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(str(c) for c in cmd), flush=True)
    stream = log.open("w", encoding="utf-8") if log else open(os.devnull, "w")
    with stream as fh:
        subprocess.run(cmd, cwd=anogen_root(), env=_env(), stdout=fh, stderr=subprocess.STDOUT, check=True)


# --------------------------------------------------------------------------
# Embeddings par type de défaut connu
# --------------------------------------------------------------------------
def known_types(cat: str) -> list[str]:
    return list(get_splits()[cat]["known_types"])


def emb_key(cat: str, dtype: str) -> str:
    if dtype not in known_types(cat):
        raise ValueError(f"Type '{dtype}' non connu pour '{cat}' : interdit avec AnoGen "
                         "(les types rares ne doivent jamais conditionner la génération)")
    return f"{cat}_{dtype}"


def embedding_path(cat: str, dtype: str) -> Path:
    key = emb_key(cat, dtype)
    mode = G.get("embedding_mode", "custom")
    if mode == "official":
        p = anogen_root() / "logs" / key / "embeddings.pt"
    else:
        p = CACHE / "embeddings" / key / "embeddings.pt"
    if not p.exists():
        raise FileNotFoundError(f"Embedding manquant : {p}")
    return p


def support_dir(cat: str, dtype: str) -> Path:
    """Dossier au format `PersonalizedBase` d'AnoGen : <dir> + <dir>_mask."""
    key = emb_key(cat, dtype)
    d = CACHE / "support" / key
    img_dir, mask_dir = d, Path(str(d) + "_mask")
    if img_dir.exists():
        shutil.rmtree(img_dir)
    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    samples = [s for s in real_train_samples(cat) if s.dtype == dtype]
    k = CFG["data"]["k_real_per_known_type"]
    if len(samples) != k:
        raise RuntimeError(f"{key} : attendu {k} défauts réels, trouvé {len(samples)}")
    for s in samples:
        src_img = Path(s.path)
        if not src_img.exists():
            # Splits figés sur un autre OS : retrouver par nom de fichier dans DATA.
            p = ROOT / CFG["data"]["root"] / cat / "test" / dtype / src_img.name
            if p.exists():
                src_img = p
        if not src_img.exists():
            raise FileNotFoundError(src_img)
        shutil.copy2(src_img, img_dir / src_img.name)
        if not s.mask_path or not Path(s.mask_path).exists():
            raise FileNotFoundError(f"Masque réel manquant pour {src_img}")
        shutil.copy2(s.mask_path, mask_dir / Path(s.mask_path).name)
    return d


def train_embedding(cat: str, dtype: str, logdir: Path | None = None) -> Path:
    """Apprend l'embedding d'un type connu sur les K=3 défauts réels du split."""
    check_setup()
    key = emb_key(cat, dtype)
    data_root = support_dir(cat, dtype)
    logs = logdir or (CACHE / "train_logs")
    logs.mkdir(parents=True, exist_ok=True)
    tag = "anogen_" + key
    cmd = [
        anogen_python(), "main.py",
        "--base", G["finetune_config"],
        "-t", "True",
        "--no-test", "True",
        "--actual_resume", str(ckpt_path()),
        "--data_root", str(data_root),
        "--init_word", G.get("init_word", "defect"),
        "-n", tag,
        "-l", str(logs),
        "--datadir_in_name", "False",
        "--gpus", "0,",
        "--max_steps", str(G.get("train_max_steps", 6100)),
        "--seed", "42",
    ]
    _run(cmd, ROOT / "logs" / f"anogen_train_{key}.log")
    cands = sorted(logs.glob(f"*_{tag}/checkpoints/embeddings.pt"))
    if not cands:
        raise RuntimeError(f"Aucun embeddings.pt produit dans {logs}/*_{tag}/checkpoints/")
    dst = CACHE / "embeddings" / key / "embeddings.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cands[-1], dst)
    print(f"[anogen] embedding {key} -> {dst}", flush=True)
    return dst


def ensure_embeddings(categories: list[str], force: bool = False) -> None:
    """Prépare tous les embeddings des types connus des catégories demandées."""
    check_setup()
    if G.get("embedding_mode", "custom") == "official":
        for cat in categories:
            for dtype in known_types(cat):
                embedding_path(cat, dtype)  # vérifie l'existence
        return
    pairs = [(cat, dtype) for cat in categories for dtype in known_types(cat)]
    if force:
        for cat, dtype in pairs:
            train_embedding(cat, dtype)
    else:
        for cat, dtype in pairs:
            if not (CACHE / "embeddings" / emb_key(cat, dtype) / "embeddings.pt").exists():
                train_embedding(cat, dtype)


# --------------------------------------------------------------------------
# Échantillonnage par lots
# --------------------------------------------------------------------------
def run_batch(items: list[dict], emb_path: Path | None, control: str = "defaut") -> list[Image.Image]:
    """Génère les items via AnoGen ; `items` = [{id, image, mask, seed}, ...].

    `control="defaut"` : embedding appris + prompt '*' (guidance scale configurée).
    `control="temoin"` : inpainting inconditionnel (même masque, aucun embedding
                         de défaut) — témoin des artefacts sans contenu défaut.
    """
    check_setup()
    if control == "defaut" and emb_path is None:
        raise ValueError("emb_path requis pour control='defaut'")
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch_", dir=CACHE) as tmp:
        tmp = Path(tmp)
        manifest = tmp / "manifest.json"
        outdir = tmp / "out"
        manifest.write_text(json.dumps(items, indent=1), encoding="utf-8")
        cmd = [
            anogen_python(), str(ROOT / "anogen" / "scripts" / "anogen_batch.py"),
            "--ckpt_path", str(ckpt_path()),
            "--eval_config", G["eval_config"],
            "--manifest", str(manifest),
            "--outdir", str(outdir),
            "--size", str(G["anogen_size"]),
            "--steps", str(G["ddim_steps"]),
            "--scale", "1.0" if control == "temoin" else str(G["guidance_scale"]),
            "--eta", str(G["ddim_eta"]),
            "--control", control,
        ]
        if control == "defaut":
            cmd += ["--embedding_path", str(emb_path)]
        _run(cmd, ROOT / "logs" / "anogen_batch.log")
        return [Image.open(outdir / f"{it['id']}.png").convert("RGB") for it in items]
