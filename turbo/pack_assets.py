#!/usr/bin/env python3
"""The iOS `vi` pack folder for VieNeu Turbo → ../work/turbo/pack (then `python3 -I ../ios/pack.py ../work/turbo/pack vi <n>`).

Run after convert_io.py, codec.py 32 64 96 128 192, frame.py, export_assets.py (the models and tables in
../work/turbo/app/vi-turbo) and clone.py (the voices catalog.py names). sea_g2p.bin comes from the Nano pack's folder.

    uv run python pack_assets.py <sea_g2p.bin>
"""
import json
import shutil
import sys
from pathlib import Path

from catalog import CLONES, PRESETS, SPEEDS

WORK = Path(__file__).resolve().parent.parent / "work/turbo"
APP, OUT = WORK / "app/vi-turbo", WORK / "pack"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
for model in ["TurboBackbone", "TurboFrame", "TurboCodec"]:
    shutil.copytree(APP / f"{model}.mlmodelc", OUT / f"{model}.mlmodelc")
for name in ["text_emb.f32", "audio_emb.f16", "codec_z.f16", "tokenizer.json"]:
    shutil.copy(APP / name, OUT / name)
shutil.copy(sys.argv[1], OUT / "sea_g2p.bin")
config = json.loads((APP / "config.json").read_text())
config["speeds"] = SPEEDS
(OUT / "config.json").write_text(json.dumps(config))

presets = {v["key"]: v for v in json.loads((APP / "voices.json").read_text())["voices"]}
voices = {}
for key, preset in PRESETS.items():
    voices[key] = {k: presets[preset][k] for k in ("anchor", "codes")}
for key, (_, variant) in CLONES.items():
    path = WORK / "clone" / f"{key}-{variant}.json"
    if not path.exists() and variant == "a":
        path = WORK / "clone" / f"{key}.json"
    clone = json.loads(path.read_text())
    voices[key] = {k: clone[k] for k in ("anchor", "codes")}
(OUT / "voices.json").write_text(json.dumps(voices))
print(len(voices), "voices →", OUT)
