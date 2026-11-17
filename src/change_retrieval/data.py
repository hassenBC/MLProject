"""Dataset access: transition labels, label masks and DINO embeddings.

Raw layout (after `scripts/prepare_data.py` extracts the zips):

    data/fsc180/FSC180_retrieval/
        IMG15/IMG_<id>.tif     2015 image, 512x512x3 uint8
        IMG/IMG_<id>.tif       recent image, 512x512x5 uint8 (RGB, NIR, elevation)
        LBL15/LBL_<id>.tif     512x512x3 uint8: ch0 change mask (0/255),
                               ch1 class in the RECENT image, ch2 class in the 2015 image
        PROMPT15/<id>.jsonl    one {"cat1_id","cat2_id",...} line per transition
    data/cafedino/
        IMG15_CAFEDINO/IMG_<id>_CAFEDINO.pt   float32 [1, 1024, 32, 32]
        IMG_CAFEDINO/IMG_<id>_CAFEDINO.pt     float32 [1, 1024, 32, 32]

A PROMPT15 line (cat1, cat2) always matches changed pixels where ch1 == cat1 and
ch2 == cat2 (572/572 checked). ch1/cat1 describe the RECENT image and ch2/cat2 the
2015 image: on changed pixels labelled ch1=vegetation, ch2=building/impervious, the
recent image is greener in 99% of pairs, and the reverse holds for the opposite case
(70 and 74 pairs). Embeddings agree (cat1 classes are predicted from IMG embeddings).

Everywhere in this code a transition is therefore stored in temporal order
(before, after) = (2015 class, recent class) = (cat2, cat1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FSC_DIR = DATA / "fsc180" / "FSC180_retrieval"
EMB_DIR = DATA / "cafedino"
PROCESSED = DATA / "processed"

# FLAIR land-cover nomenclature: ids found in PROMPT15 plus 16/17, which appear only in LBL15.
CLASSES: dict[int, str] = {
    1: "building",
    2: "pervious surface",
    3: "impervious surface",
    4: "bare soil",
    5: "water",
    6: "coniferous",
    7: "deciduous",
    8: "brushwood",
    9: "vineyard",
    10: "herbaceous vegetation",
    11: "agricultural land",
    12: "plowed land",
    13: "swimming_pool",
    14: "snow",
    15: "clear cut",
    16: "mixed",  # in the masks only, never part of a listed transition
    17: "ligneous",  # idem
    18: "greenhouse",
    19: "other",
}

Transition = tuple[int, int]


def transition_name(t: Transition) -> str:
    return f"{CLASSES.get(t[0], t[0])} -> {CLASSES.get(t[1], t[1])}"


def parse_transitions(jsonl_text: str) -> list[Transition]:
    """Parse a PROMPT15 .jsonl file into sorted (before, after) = (cat2_id, cat1_id) transitions."""
    out = set()
    for line in jsonl_text.splitlines():
        if line.strip():
            r = json.loads(line)
            out.add((int(r["cat2_id"]), int(r["cat1_id"])))
    return sorted(out)


def transitions_from_mask(lbl: np.ndarray, min_pixels: int = 1) -> list[Transition]:
    """Derive (before, after) = (ch2, ch1) transitions from an LBL15 mask (H, W, 3).

    Keeps pairs covering at least `min_pixels` changed pixels.
    Listed PROMPT15 transitions cover >= 524 px, so the original labels
    likely used a minimum-area threshold around that value.
    """
    changed = lbl[..., 0] > 0
    a = lbl[..., 2][changed].astype(np.int64)  # 2015 (before)
    b = lbl[..., 1][changed].astype(np.int64)  # recent (after)
    keys, counts = np.unique(a * 256 + b, return_counts=True)
    return sorted((int(k // 256), int(k % 256)) for k, c in zip(keys, counts) if c >= min_pixels and k // 256 != k % 256)


def patch_change_fraction(lbl: np.ndarray, grid: int = 32) -> np.ndarray:
    """Fraction of changed pixels in each cell of a grid x grid partition (aligned with the embedding grid)."""
    changed = (lbl[..., 0] > 0).astype(np.float32)
    h, w = changed.shape
    return changed.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3))


def read_tif(path: Path) -> np.ndarray:
    import tifffile

    return tifffile.imread(path)


def load_label_mask(pair_id: str, fsc_dir: Path = FSC_DIR) -> np.ndarray:
    return read_tif(fsc_dir / "LBL15" / f"LBL_{pair_id}.tif")


def load_images(pair_id: str, fsc_dir: Path = FSC_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (2015 image, recent image)."""
    return read_tif(fsc_dir / "IMG15" / f"IMG_{pair_id}.tif"), read_tif(fsc_dir / "IMG" / f"IMG_{pair_id}.tif")


def load_embeddings(pair_id: str, emb_dir: Path = EMB_DIR):
    """Return (2015, recent) DINO embeddings as float32 tensors of shape [1024, 32, 32]."""
    import torch

    def _load(folder: str):
        t = torch.load(emb_dir / folder / f"IMG_{pair_id}_CAFEDINO.pt", map_location="cpu", weights_only=True)
        return t.squeeze(0).float()

    return _load("IMG15_CAFEDINO"), _load("IMG_CAFEDINO")


@dataclass
class PairIndex:
    """All pairs with their transition sets, loaded from data/processed/pairs.json."""

    ids: list[str]
    transitions: list[list[Transition]]

    @classmethod
    def load(cls, processed: Path = PROCESSED) -> "PairIndex":
        d = json.loads((processed / "pairs.json").read_text())
        return cls(ids=[p["id"] for p in d], transitions=[[tuple(t) for t in p["transitions"]] for p in d])

    def all_transitions(self) -> list[Transition]:
        return sorted({t for ts in self.transitions for t in ts})

    def relevance(self, queries: list[Transition], idx: np.ndarray | None = None) -> np.ndarray:
        """Binary matrix [n_pairs, n_queries]: 1 if the pair contains the query transition."""
        rows = range(len(self.ids)) if idx is None else idx
        return np.array([[q in set(self.transitions[i]) for q in queries] for i in rows], dtype=bool).reshape(len(rows), len(queries))


def load_splits(processed: Path = PROCESSED) -> dict[str, list[int]]:
    return json.loads((processed / "splits.json").read_text())
