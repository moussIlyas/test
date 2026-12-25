"""Échantillonnage par lots AnoGen (à exécuter dans DIFFUSION/, Python legacy).

Charge le LDM et l'embedding une seule fois pour toute une série de paires
(image normale, masque), contrairement à `scripts/txt2img.py` qui recharge le
modèle à chaque appel. Le manifeste JSON contient :
    [{"id": "000", "image": "/abs/normal.png", "mask": "/abs/mask.png", "seed": 42}, ...]

Convention de masque (identique à `scripts/txt2img.py`) : blanc = zone à
générer, noir = zone conservée depuis l'image normale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config


def preprocess_image(path: str, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    arr = (np.asarray(img).astype(np.float32) / 127.5 - 1.0)
    return rearrange(torch.from_numpy(arr), "h w c -> c h w").contiguous().float()


def preprocess_mask(path: str, h: int, w: int) -> torch.Tensor:
    m = Image.open(path).convert("L").resize((w, h), Image.Resampling.BILINEAR)
    # 1 = conserver x0 (noir), 0 = générer (blanc)
    return 1.0 - torch.from_numpy((np.asarray(m) > 127).astype(np.float32))


def load_model(config_path: str, ckpt_path: str, device: torch.device):
    config = OmegaConf.load(config_path)
    print(f"Chargement LDM : {ckpt_path}", flush=True)
    pl_sd = torch.load(ckpt_path, map_location="cpu")
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(pl_sd["state_dict"], strict=False)
    print(f"  {len(m)} clés manquantes, {len(u)} inattendues", flush=True)
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--eval_config", default="configs/latent-diffusion/txt2img-1p4B-eval_with_tokens.yaml")
    ap.add_argument("--embedding_path", default=None)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--prompt", default="*")
    ap.add_argument("--control", choices=["defaut", "temoin"], default="defaut")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.eval_config, a.ckpt_path, device)
    if a.control == "defaut":
        if not a.embedding_path:
            raise ValueError("--embedding_path est requis pour --control defaut")
        model.embedding_manager.load(a.embedding_path)
        prompt, scale = a.prompt, a.scale
    else:
        # Témoin : même inpainting, mais sans aucun embedding de défaut ni CFG.
        prompt, scale = "", 1.0
    sampler = DDIMSampler(model)

    with torch.no_grad():
        c = model.get_learned_conditioning([prompt])
        uc = model.get_learned_conditioning([""]) if scale != 1.0 else None

        items = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        outdir = Path(a.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        h = w = a.size // 8
        for it in items:
            torch.manual_seed(int(it["seed"]))
            np.random.seed(int(it["seed"]))
            x0 = preprocess_image(it["image"], a.size).unsqueeze(0).to(device)
            x0 = model.get_first_stage_encoding(model.encode_first_stage(x0)).detach()
            mask = preprocess_mask(it["mask"], h, w).unsqueeze(0).unsqueeze(0).to(device)
            samples, _ = sampler.sample(
                S=a.steps,
                conditioning=c,
                batch_size=1,
                shape=[4, h, w],
                verbose=False,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=uc,
                eta=a.eta,
                x0=x0,
                mask=mask,
            )
            dec = model.decode_first_stage(samples)
            dec = torch.clamp((dec + 1.0) / 2.0, min=0.0, max=1.0)
            arr = (255.0 * rearrange(dec[0].cpu().numpy(), "c h w -> h w c")).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(outdir / f"{it['id']}.png")
            del x0, mask, samples, dec
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [{a.control}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
