#!/usr/bin/env python3
"""A Turbo voice from a reference clip (nano/vbee_ref.py), replacing one preset under the app's key in the app's voices.json.

    uv run python clone.py trung_hieu=../work/nano/vbee/<code>.wav …
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from vieneu import Vieneu
from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint

WORK = Path(__file__).resolve().parent.parent / "work/turbo"
model = load_v3_turbo_checkpoint(str(WORK / "vieneu"), subfolder="update", device=torch.device("cpu")).eval()
tts = Vieneu()
(WORK / "clone").mkdir(exist_ok=True)
for pair in sys.argv[1:]:
    key, clip = pair.split("=", 1)
    # The first sentences, up to the longest pause between 5 and 10 s: a longer reference eats the 384-row cache.
    x, sr = sf.read(clip)
    w = sr // 100
    best, start = (0, 0), None
    for i in range((len(x) - w) // w + 1):
        quiet = i * w < len(x) - w and np.sqrt(np.mean(x[i * w:(i + 1) * w] ** 2)) < 0.01
        if quiet and start is None:
            start = i
        if not quiet and start is not None:
            if 500 <= start <= 1000:
                best = max(best, (i - start, start))
            start = None
    ref = WORK / "clone" / f"{key}-ref.wav"
    sf.write(ref, x[:(best[1] + min(best[0], 20)) * w] if best[0] else x[:8 * sr], sr)
    speaker, codes = tts.encode_reference(str(ref), denoise=False)
    codes = np.asarray(codes)
    with torch.no_grad():
        anchor = model.xvec_proj(torch.tensor(np.asarray(speaker), dtype=torch.float32).reshape(1, -1))[0]
    out = WORK / "clone" / f"{key}.json"
    out.write_text(json.dumps({"key": key, "codes": codes.tolist(), "anchor": [round(float(v), 6) for v in anchor]}))
    print(key, "codes", codes.shape, "ref %.1f s" % (sf.info(ref).duration), flush=True)
