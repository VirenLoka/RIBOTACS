"""SELFIES tokenisation for discrete flow matching.

SELFIES is used instead of SMILES because every token sequence it can produce
decodes to a chemically valid molecule. For a generative model that is the
difference between "validity is a metric to report" and "validity is a
guarantee", and with only ~180 actives per target we cannot afford to spend
samples on parse failures.

Sequences are fixed-length and padded. [PAD] is an ordinary vocabulary entry,
so the model learns where a molecule ends rather than needing a stop rule; the
flow unmasks all positions and trailing [PAD] decides the length.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

PAD, MASK = "[nop]", "[MASK]"


@dataclass
class SelfiesVocab:
    itos: list[str]
    max_len: int

    def __post_init__(self):
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.mask_id = self.stoi[MASK]

    @property
    def size(self) -> int:
        return len(self.itos)

    def encode(self, selfies_str: str) -> np.ndarray | None:
        import selfies as sf
        toks = list(sf.split_selfies(selfies_str))
        if len(toks) > self.max_len:
            return None
        ids = np.full(self.max_len, self.pad_id, dtype=np.int64)
        for i, t in enumerate(toks):
            j = self.stoi.get(t)
            if j is None:
                return None
            ids[i] = j
        return ids

    def decode(self, ids) -> str:
        """Token ids -> SMILES. Returns '' if the result will not parse."""
        import selfies as sf
        from rdkit import Chem
        # [nop] marks the end of the molecule, so decoding STOPS there.
        # Skipping it instead would silently splice together fragments that
        # sit either side of a padding token and invent a molecule the model
        # never proposed.
        toks = []
        for i in np.asarray(ids).tolist():
            s = self.itos[i]
            if s == PAD:
                break
            if s == MASK:
                continue          # should not survive sampling; drop defensively
            toks.append(s)
        try:
            smi = sf.decoder("".join(toks))
        except Exception:
            return ""
        m = Chem.MolFromSmiles(smi) if smi else None
        return Chem.MolToSmiles(m) if m else ""

    def save(self, path: str) -> None:
        json.dump({"itos": self.itos, "max_len": self.max_len}, open(path, "w"))

    @staticmethod
    def load(path: str) -> "SelfiesVocab":
        d = json.load(open(path))
        return SelfiesVocab(d["itos"], d["max_len"])


def smiles_to_selfies(smiles: str) -> str | None:
    import selfies as sf
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        return sf.encoder(Chem.MolToSmiles(m))
    except Exception:
        return None


def build_vocab(selfies_list, max_len: int | None = None,
                len_quantile: float = 0.995) -> SelfiesVocab:
    import selfies as sf
    alphabet, lengths = set(), []
    for s in selfies_list:
        toks = list(sf.split_selfies(s))
        alphabet.update(toks)
        lengths.append(len(toks))
    if max_len is None:
        max_len = int(np.quantile(lengths, len_quantile))
    itos = [PAD, MASK] + sorted(alphabet - {PAD, MASK})
    return SelfiesVocab(itos, max_len)
