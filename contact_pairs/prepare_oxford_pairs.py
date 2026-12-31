"""Every contact pair that the plan allows in the Oxford rest recordings, off medication, cleaned with the code of notebooks/09_oxford_loader.ipynb.

Usage: python prepare_oxford_pairs.py <folder nm000446>      Writes data/ox_off_all_pairs.npz. No coupling is computed."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
cells = json.load(open(ROOT / "notebooks" / "09_oxford_loader.ipynb", encoding="utf-8"))["cells"]; L = {}
for i in (1, 3, 5, 7, 9, 11): exec("".join(cells[i]["source"]), L)

out = {}
for s in L["OFF_PATIENTS"]:
    f = next(Path(sys.argv[1]).glob(f"sub-{s}/ses-medoff/ieeg/*_task-rest_*_ieeg.vhdr")); rows = L["load_rest"](f)[0]; best = L["choose"](rows)
    for r in rows:
        k = f"{s}_{r['side']}_{r['pair'][1:]}"; out[k + "_x"], out[k + "_g"], out[k + "_b"] = r["x"], r["good"], np.array([r["beta_over"], r["tremor_beta"]], float)
    print(s, "main pair", best["pair"], " all:", ", ".join(f"{r['pair']} {r['good_s']:.0f} s" for r in rows))
np.savez_compressed(ROOT / "data" / "ox_off_all_pairs.npz", **out)
