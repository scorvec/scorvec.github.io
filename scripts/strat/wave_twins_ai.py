#!/usr/bin/env python3
"""Does NeuralGCM v2 resolve the stratosphere? Its layers, the state between steps and its speed.

python wave_twins_ai.py --model /path/to/v2.0_coupled_atm_ocean_1_4_deg
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import jax
import numpy as np
from flax import nnx
from terrax.core import api, checkpointing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    a = ap.parse_args()
    config = (a.model / "fiddle_config" / "metadata").read_text(errors="ignore")
    print("names in the config:", sorted(set(re.findall(r"\w*(?:Levels|LonLatGrid|SphericalHarmonicGrid)\w*", config))))
    for m in list(re.finditer(r"HybridLevels|SigmaLevels|a_boundaries|b_boundaries", config))[:6]:
        print("...", config[m.start() : m.start() + 700].replace("\n", " "))
    t0 = time.time()
    model = checkpointing.load_model_checkpoint(str(a.model))
    print(
        f"loaded in {time.time() - t0:.0f} s", type(model).__name__, api.InferenceModel.from_model_api(model).timestep
    )
    seen = set()
    for path, v in nnx.to_flat_state(nnx.state(model)):
        x = v.get_value() if hasattr(v, "get_value") else v
        for f in jax.tree.leaves(x, is_leaf=lambda q: hasattr(q, "axes")):
            for c in getattr(f, "axes", {}).values():
                if "evels" in type(c).__name__ and repr(c) not in seen:
                    seen.add(repr(c))
                    print(type(c).__name__, "at", ".".join(map(str, path))[:150], repr(c)[:900])
    for name, part in nnx.iter_modules(model):
        for k, c in vars(part).items():
            if "Hybrid" in type(c).__name__ or "SigmaLevels" in type(c).__name__:
                if repr(c) in seen:
                    continue
                seen.add(repr(c))
                print("coordinate", ".".join(map(str, name)), k, type(c).__name__)
                for q in ("a_boundaries", "b_boundaries", "boundaries"):
                    if hasattr(c, q):
                        print("  ", q, np.asarray(getattr(c, q)).round(4).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
