"""Write a flow checkpoint and its band table as one file.

    python scripts/train/pack_checkpoint.py out/step3/F3L_60k_s1.pt poleflow.pt

The band table of a checkpoint (`<checkpoint>.bands.json`, fitted by
`fit_band_calibration.py`) is read from beside the checkpoint.  A file that travels alone loses
it, and the report then states plain sample quantiles in its second table.  The packed file
holds the table in its `meta`, where `load_flow` finds it; the weights are unchanged.  It also
carries the name of the model, `poleflow`, and the name the checkpoint was trained under
(`F3L_60k_s1` in docs/TRAINING.md); `poleflow info` prints both.
"""
import sys
from pathlib import Path

sys.path.insert(0, "src")
import torch

from poleflow.models.flow import load_flow, save_flow

src, dst = sys.argv[1], sys.argv[2]
flow = load_flow(src)
if not flow.meta.get("band_calibration"):
    sys.exit(f"{src}.bands.json not found: nothing to pack")
meta = {**flow.meta, "name": "poleflow", "trained_as": Path(src).name.removesuffix(".pt")}
save_flow(flow, dst, **meta)
back = load_flow(dst)
same = all(torch.equal(a, b) for a, b in zip(flow.state_dict().values(), back.state_dict().values()))
assert same and back.meta["band_calibration"] == flow.meta["band_calibration"]
print(f"{dst}: weights of {src} and its band table, in one file")
