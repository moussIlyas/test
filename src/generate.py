"""Génération de défauts synthétiques par AnoGen (few-shot anomaly generation).

Entrées : uniquement les images `train_normal` (train/good hors validation) et,
pour apprendre les embeddings des types CONNUS, les K=3 défauts réels de
`configs/splits.json`. Les types rares et les images de test d'évaluation ne
sont jamais utilisés pour la génération ni le conditionnement.

Masques procéduraux SAUVEGARDÉS (ils servent d'étiquettes pixel au détecteur).

kind = "defaut"  : embedding d'un type connu + image normale + masque (régime R3)
kind = "temoin"  : même image, même masque, inpainting inconditionnel sans
                   embedding de défaut (ablation : artefacts seuls)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import anogen  # noqa: E402
from src.common import CFG, SIZE, SYNTH, ROOT, get_splits, set_seed  # noqa: E402

G = CFG["generator"]
DSIZE = G["diffusion_size"]
SHAPES = ["coupure", "fissure", "tache", "eclat"]


# --------------------------------------------------------------------------
# Masques procéduraux (inchangés par rapport au protocole initial)
# --------------------------------------------------------------------------
def object_mask(img: Image.Image, cat: str) -> np.ndarray:
    """Région d'intérêt où placer un défaut, propre à chaque catégorie."""
    a = np.asarray(img, dtype=np.float32)
    H, W = a.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    if cat == "cable":            # les trois conducteurs, au centre de la section
        m = (xx - W / 2) ** 2 + (yy - H / 2) ** 2 < (0.30 * W) ** 2
    elif cat == "transistor":     # boîtier noir + pattes argentées (faible saturation)
        mx, mn = a.max(-1), a.min(-1)
        sat = (mx - mn) / (mx + 1e-6)
        box = (xx > 0.25 * W) & (xx < 0.75 * W) & (yy > 0.08 * H) & (yy < 0.80 * H)
        m = (sat < 0.30) & box
    else:                         # screw : objet sombre sur fond clair uniforme
        g = a.mean(-1)
        border = np.concatenate([g[:16].ravel(), g[-16:].ravel(), g[:, :16].ravel(), g[:, -16:].ravel()])
        m = (np.median(border) - g) > 30
    m = Image.fromarray((m * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    return np.asarray(m) > 127


def pick_point(rng, obj: np.ndarray) -> tuple[int, int]:
    m = 48
    ys, xs = np.where(obj[m:-m, m:-m])
    if len(ys) == 0:
        return int(rng.integers(DSIZE // 3, 2 * DSIZE // 3)), int(rng.integers(DSIZE // 3, 2 * DSIZE // 3))
    i = int(rng.integers(len(ys)))
    return int(xs[i] + m), int(ys[i] + m)


def draw_shape(draw, rng, shape: str, c: tuple[int, int]) -> None:
    x, y = c
    if shape == "fissure":
        pts, ang = [(x, y)], rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(3, 7))):
            ang += rng.uniform(-0.6, 0.6)
            L = rng.uniform(12, 26)
            pts.append((pts[-1][0] + L * np.cos(ang), pts[-1][1] + L * np.sin(ang)))
        draw.line(pts, fill=255, width=int(rng.integers(5, 10)), joint="curve")
    elif shape == "tache":
        for _ in range(int(rng.integers(3, 7))):
            cx, cy = x + rng.normal(0, 16), y + rng.normal(0, 16)
            r = rng.uniform(6, 16)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    elif shape == "eclat":
        a = np.sort(rng.uniform(0, 2 * np.pi, 7))
        r = rng.uniform(14, 34, 7)
        draw.polygon([(x + ri * np.cos(ai), y + ri * np.sin(ai)) for ai, ri in zip(a, r)], fill=255)
    elif shape == "coupure":
        ang = rng.uniform(0, np.pi)
        L = rng.uniform(24, 48)
        dx, dy = np.cos(ang) * L, np.sin(ang) * L
        draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=255, width=int(rng.integers(10, 18)))


def make_mask(img: Image.Image, shape: str, rng, cat: str) -> Image.Image:
    """Masque procédural ; on retient le premier tirage majoritairement sur l'objet."""
    obj = object_mask(img, cat)
    for _ in range(20):
        m = Image.new("L", (DSIZE, DSIZE), 0)
        draw_shape(ImageDraw.Draw(m), rng, shape, pick_point(rng, obj))
        a = np.asarray(m) > 127
        frac = a.mean()
        on_obj = (a & obj).sum() / max(1, a.sum())
        if 0.003 < frac < 0.06 and on_obj > 0.6:
            break
    # Le défaut est restreint à l'objet (dilaté) pour rester physiquement plausible.
    objd = np.asarray(Image.fromarray((obj * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127
    return Image.fromarray(((a & objd) * 255).astype(np.uint8))


def composite(base: Image.Image, gen: Image.Image, inpaint_mask: Image.Image) -> Image.Image:
    soft = np.asarray(inpaint_mask.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)[..., None] / 255
    out = soft * np.asarray(gen, np.float32) + (1 - soft) * np.asarray(base, np.float32)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def _resolve(path: str, cat: str) -> Path:
    """Les splits étant figés, retrouver l'image même si le chemin vient d'un autre OS."""
    p = Path(path)
    if p.exists():
        return p
    alt = ROOT / CFG["data"]["root"] / cat / "train" / "good" / p.name
    return alt if alt.exists() else p


# --------------------------------------------------------------------------
def generate(cat: str, seed: int, kind: str, n: int) -> None:
    out = SYNTH / kind / f"seed{seed}" / cat
    (out / "masks").mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "cache" / "anogen" / "io"
    tmp.mkdir(parents=True, exist_ok=True)

    # Même rng pour 'defaut' et 'temoin' => mêmes bases et mêmes masques (appariement).
    cat_idx = CFG["data"]["categories"].index(cat)
    rng = np.random.default_rng(seed * 1000 + cat_idx)
    bases_all = get_splits()[cat]["train_normal"]
    known = anogen.known_types(cat)
    control = "temoin" if kind == "temoin" else "defaut"

    # 1) Prépare les (image normale, masque) exactement comme la version SD v1.5.
    plan = []
    for i in range(n):
        dtype = known[i % len(known)]
        shape = SHAPES[i % len(SHAPES)]
        bpath = _resolve(bases_all[int(rng.integers(len(bases_all)))], cat)
        base = Image.open(bpath).convert("RGB").resize((DSIZE, DSIZE), Image.Resampling.LANCZOS)
        core = make_mask(base, shape, rng, cat)
        dil = core.filter(ImageFilter.MaxFilter(9))
        sid = f"{i:03d}"
        base_p, mask_p = tmp / f"{cat}_seed{seed}_{sid}_base.png", tmp / f"{cat}_seed{seed}_{sid}_mask.png"
        base.resize((G["anogen_size"], G["anogen_size"]), Image.Resampling.LANCZOS).save(base_p)
        dil.resize((G["anogen_size"], G["anogen_size"]), Image.Resampling.BILINEAR).save(mask_p)
        plan.append({
            "i": i, "id": sid, "dtype": dtype, "shape": shape, "bpath": bpath,
            "base": base, "core": core, "dil": dil,
            "image": str(base_p.resolve()), "mask": str(mask_p.resolve()),
            "seed": seed * 100_000 + cat_idx * 10_000 + i,
        })

    # 2) Appelle AnoGen par groupe d'embedding (1 chargement du LDM par type connu).
    t0 = time.time()
    by_dtype: dict[str, list[dict]] = {}
    for it in plan:
        by_dtype.setdefault(it["dtype"], []).append(it)
    results: dict[str, Image.Image] = {}
    for dtype, grp in by_dtype.items():
        emb = None if control == "temoin" else anogen.embedding_path(cat, dtype)
        imgs = anogen.run_batch(grp, emb, control=control)
        results.update({it["id"]: img for it, img in zip(grp, imgs)})

    # 3) Recolle l'extérieur du masque et écrit le contrat image + masque + meta.json.
    meta = []
    for it in plan:
        sid, base, dil, img = it["id"], it["base"], it["dil"], results[it["id"]]
        base_s = base.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        lab = dil.resize((SIZE, SIZE), Image.Resampling.NEAREST)
        dil_s = dil.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        if G.get("composite_outside_mask", True):
            img = composite(base_s, img, dil_s)
        img.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(out / f"synth_{sid}.png")
        lab.save(out / "masks" / f"synth_{sid}_mask.png")
        a, b = np.asarray(base_s, np.float32), np.asarray(img, np.float32)
        mm = np.asarray(lab) > 127
        meta.append({
            "image": f"synth_{sid}.png", "mask": f"masks/synth_{sid}_mask.png",
            "defaut": it["dtype"],
            "prompt": "*" if control == "defaut" else "(inconditionnel)",
            "embedding": f"{cat}_{it['dtype']}" if control == "defaut" else None,
            "base": Path(it["bpath"]).name,
            "surface_pct": float(100 * mm.mean()),
            "ecart_moyen_masque": float(np.abs(a[mm] - b[mm]).mean()),
        })
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[{kind} seed={seed}] {cat}: {len(meta)} images en {time.time() - t0:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=CFG["seeds"])
    ap.add_argument("--kinds", nargs="+", default=["defaut"])
    ap.add_argument("--categories", nargs="+", default=CFG["data"]["categories"])
    ap.add_argument("--n", type=int, default=G["n_per_category"])
    ap.add_argument("--force", action="store_true", help="refaire les images même si meta.json existe")
    ap.add_argument("--train-embeddings", action="store_true",
                    help="ré-entraîner les embeddings AnoGen sur les K=3 défauts réels")
    a = ap.parse_args()
    anogen.ensure_embeddings(a.categories, force=a.train_embeddings)
    for kind in a.kinds:
        for seed in a.seeds:
            for cat in a.categories:
                done = SYNTH / kind / f"seed{seed}" / cat / "meta.json"
                if done.exists() and not a.force:
                    print(f"skip {done}")
                    continue
                set_seed(seed)
                generate(cat, seed, kind, a.n)


if __name__ == "__main__":
    main()
