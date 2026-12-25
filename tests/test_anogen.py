"""Tests du pont AnoGen sans charger le modèle LDM (ni GPU).

    python tests/test_anogen.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import anogen, common, generate  # noqa: E402


def test_emb_key_refuse_les_types_rares():
    rare = common.get_splits()["cable"]["rare_types"][0]
    try:
        anogen.emb_key("cable", rare)
    except ValueError:
        pass
    else:
        raise AssertionError("un type rare a été accepté comme condition")
    assert anogen.emb_key("cable", "bent_wire") == "cable_bent_wire"


def test_masque_anogen_polarite():
    """Blanc = générer (mask=0), noir = conserver x0 (mask=1)."""
    src = (Path(__file__).resolve().parents[1] / "anogen" / "scripts" / "anogen_batch.py").read_text()
    expr = "return 1.0 - torch.from_numpy((np.asarray(m) > 127).astype(np.float32))"
    assert expr in src, "la convention de masque d'AnoGen a changé"
    m = np.zeros((16, 16), dtype=np.uint8)
    m[4:8, 4:8] = 255
    arr = 1.0 - (np.asarray(Image.fromarray(m).convert("L")) > 127).astype(np.float32)
    assert arr[5, 5] == 0.0 and arr[0, 0] == 1.0


def test_support_dir_et_generation(tmp: Path):
    """Jeu de données minimal : vérifie le support K=3 et le contrat de sortie."""
    cat, dtype = "screw", "scratch_head"
    k = common.CFG["data"]["k_real_per_known_type"]
    data = tmp / "data" / "mvtec" / cat
    (data / "train" / "good").mkdir(parents=True)
    (data / "test" / dtype).mkdir(parents=True)
    (data / "ground_truth" / dtype).mkdir(parents=True)
    normals = []
    yy, xx = np.mgrid[:generate.DSIZE, :generate.DSIZE]
    disc = (xx - generate.DSIZE / 2) ** 2 + (yy - generate.DSIZE / 2) ** 2 < (0.25 * generate.DSIZE) ** 2
    for i in range(k + 2):
        p = data / "train" / "good" / f"{i:03d}.png"
        arr = np.full((generate.DSIZE, generate.DSIZE, 3), 210 + i, np.uint8)
        arr[disc] = (40 + i, 40 + i, 40 + i)
        Image.fromarray(arr).save(p)
        normals.append(str(p))
    reals, masks = [], []
    for i in range(k):
        p = data / "test" / dtype / f"{i:03d}.png"
        Image.fromarray(np.full((256, 256, 3), 60 * i, np.uint8)).save(p)
        mp = data / "ground_truth" / dtype / f"{i:03d}_mask.png"
        m = np.zeros((256, 256), np.uint8)
        m[100:140, 100:140] = 255
        Image.fromarray(m).save(mp)
        reals.append(str(p))
        masks.append(str(mp))
    splits = {
        cat: {
            "known_types": [dtype], "rare_types": ["thread_side", "thread_top"],
            "train_normal": normals, "val_normal": [],
            "real_train_defects": reals, "evaluation": [],
        }
    }
    common.SPLITS = tmp / "splits.json"
    common.SPLITS.write_text(json.dumps(splits), encoding="utf-8")
    common.DATA = data.parent
    common.CFG = dict(common.CFG, **{"data": dict(common.CFG["data"], root="data/mvtec")})

    # Support AnoGen au format PersonalizedBase (<dir> + <dir>_mask)
    common.CACHE = anogen.CACHE = tmp / "cache" / "anogen"
    common.SYNTH = generate.SYNTH = tmp / "synthetiques"
    d = anogen.support_dir(cat, dtype)
    assert len(list(d.glob("*.png"))) == k
    assert len(list(Path(str(d) + "_mask").glob("*_mask.png"))) == k

    # Faux générateur : ajoute un carré sombre dans le masque, sans LDM.
    def fake_batch(items, emb, control="defaut"):
        out = []
        for it in items:
            im = np.asarray(Image.open(it["image"]).convert("RGB"), np.float32)
            mm = np.asarray(Image.open(it["mask"]).convert("L")) > 127
            im[mm] = 0
            out.append(Image.fromarray(im.astype(np.uint8)))
        return out

    saved = (anogen.check_setup, anogen.embedding_path, anogen.run_batch)
    anogen.check_setup = lambda: None
    anogen.embedding_path = lambda c, t: tmp / "emb.pt"
    anogen.run_batch = fake_batch
    try:
        generate.generate(cat, 42, "defaut", 4)
        out = common.SYNTH / "defaut" / "seed42" / cat
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        assert len(meta) == 4
        for m in meta:
            assert set(m) >= {"image", "mask", "defaut", "base", "surface_pct", "ecart_moyen_masque"}
            assert m["defaut"] == dtype
            assert (out / m["image"]).exists() and (out / m["mask"]).exists()
            assert m["ecart_moyen_masque"] > 0
            assert Image.open(out / m["mask"]).mode == "L"
        assert len(common.synth_samples(cat, 42, "defaut")) == 4
        generate.generate(cat, 42, "temoin", 2)
        assert len(json.loads((common.SYNTH / "temoin" / "seed42" / cat / "meta.json").read_text())) == 2
    finally:
        anogen.check_setup, anogen.embedding_path, anogen.run_batch = saved
    print("tests/test_anogen.py : OK")


def test_commandes_anogen(tmp: Path):
    """Vérifie les arguments transmis aux scripts AnoGen (sans lancer le LDM)."""
    captured = []
    saved = (anogen.check_setup, anogen._run, anogen.anogen_root, anogen.anogen_python, anogen.ckpt_path)
    anogen.check_setup = lambda: None
    def fake_run(cmd, log=None):
        captured.append(cmd)
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text())
        outdir = Path(cmd[cmd.index("--outdir") + 1])
        outdir.mkdir(parents=True, exist_ok=True)
        for it in manifest:
            Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(outdir / f"{it['id']}.png")

    anogen._run = fake_run
    anogen.anogen_root = lambda: tmp / "DIFFUSION"
    anogen.anogen_python = lambda: "python3.8"
    anogen.ckpt_path = lambda: tmp / "DIFFUSION" / "model.ckpt"
    try:
        anogen.run_batch(
            [{"id": "000", "image": str(tmp / "a.png"), "mask": str(tmp / "m.png"), "seed": 42}],
            tmp / "embeddings.pt", control="defaut",
        )
        cmd = captured[-1]
        assert cmd[:2] == ["python3.8", str(Path(__file__).resolve().parents[1] / "anogen/scripts/anogen_batch.py")]
        assert "--embedding_path" in cmd and str(tmp / "embeddings.pt") in cmd
        assert "--control" in cmd and cmd[cmd.index("--control") + 1] == "defaut"
        assert "--scale" in cmd and cmd[cmd.index("--scale") + 1] == str(anogen.G["guidance_scale"])
        anogen.run_batch([], None, control="temoin")
        assert captured[-1][captured[-1].index("--control") + 1] == "temoin"
        assert "--embedding_path" not in captured[-1]
    finally:
        anogen.check_setup, anogen._run, anogen.anogen_root, anogen.anogen_python, anogen.ckpt_path = saved


if __name__ == "__main__":
    test_emb_key_refuse_les_types_rares()
    test_masque_anogen_polarite()
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as t:
        test_support_dir_et_generation(Path(t))
        test_commandes_anogen(Path(t))
    print("tests/test_anogen.py : toutes les vérifications OK")
