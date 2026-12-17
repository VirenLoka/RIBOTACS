"""Sample molecules for each RNA target and write them out for evaluation."""
from __future__ import annotations

import argparse
import json
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.data import build_compound_table           # noqa: E402
from ribotac.condition import build_condition_bank      # noqa: E402
from ribotac.flow import RiboFlow, FlowConfig, sample   # noqa: E402
from ribotac.tokens import SelfiesVocab                 # noqa: E402

RUNS = "/home/jovyan/RIBOTAC/runs"
CORPUS = "/home/jovyan/RIBOTAC/data/corpus"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{RUNS}/finetune.pt")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--targets", default="", help="comma-separated; default all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=f"{RUNS}/samples.json")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)

    vocab = SelfiesVocab.load(f"{CORPUS}/vocab.json")
    tbl, _ = build_compound_table()
    bank = build_condition_bank(verbose=False)
    names = tbl.targets["target"].tolist()
    want = [s for s in a.targets.split(",") if s] or names

    ck = torch.load(a.ckpt, map_location="cpu")
    model = RiboFlow(FlowConfig(**ck["cfg"])).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {a.ckpt} (step {ck['step']}), cfg_scale {a.cfg_scale}", flush=True)

    out = {}
    for nm in want:
        t = names.index(nm)
        got = []
        while len(got) < a.n:
            b = min(a.batch, a.n - len(got))
            cond = bank.cond[t:t + 1].expand(b, -1, -1).to(dev)
            cmask = bank.valid[t:t + 1].expand(b, -1).to(dev)
            with torch.no_grad():
                ids = sample(model, b, vocab.mask_id, cond, cmask,
                             steps=a.steps, cfg_scale=a.cfg_scale, device=dev)
            got += [s for s in (vocab.decode(r) for r in ids.cpu().numpy()) if s]
        out[nm] = got[:a.n]
        print(f"  {nm:<16} {len(out[nm])} molecules, "
              f"{len(set(out[nm]))} unique", flush=True)

    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
