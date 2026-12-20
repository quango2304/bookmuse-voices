#!/usr/bin/env python3
"""One whole 80 ms frame of the acoustic decoder as one Core ML call: the 17 slots unrolled, the heads and the sampling
inside, so the app calls Core ML once a frame instead of running 17 tiny steps → ../work/turbo/coreml-io/TurboFrame.mlpackage.

Inputs: hidden (1, 768) the backbone's row · seen (16, 1024) 1 where the code is in the repetition window ·
noise (16, 25) Gumbel noise over the top-k. Outputs: codes (16) · text (1, 419) the first slot's logits (the end check).

    uv run python frame.py
"""
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint

import modules as M

WORK = Path(__file__).resolve().parent.parent / "work/turbo"
TEMPERATURE, TOP_K, TOP_P, PENALTY, SPEECH_START = 0.8, 25, 0.95, 1.2, 5


class Frame(nn.Module):
    def __init__(self, model):
        super().__init__()
        ad = model.acoustic_decoder
        assert len(ad.layers) == 1
        self.layer = ad.layers[0]
        self.norm_w = ad.norm.weight.detach()
        self.eps = model.config.rms_norm_eps
        self.register_buffer("audio", torch.stack([e.weight for e in model.audio_embeddings]).detach())
        self.register_buffer("text", model.text_embeddings.weight.detach().clone())
        self.register_buffer("slot", ad.slot_pos_emb.weight.detach().clone())

    def step(self, x, keys, values):
        layer, a, H, NH, D = self.layer, self.layer.attn, M.H, M.NH_LOC, M.HD_LOC
        qkv = a.qkv(M.rms(x, layer.norm1.weight, self.eps))
        q = M.rms(qkv[..., :H].view(1, 1, NH, D).transpose(1, 2), a.q_norm.weight, self.eps)
        k = M.rms(qkv[..., H:2 * H].view(1, 1, NH, D).transpose(1, 2), a.k_norm.weight, self.eps)
        v = qkv[..., 2 * H:].view(1, 1, NH, D).transpose(1, 2)
        keys = k if keys is None else torch.cat([keys, k], dim=2)
        values = v if values is None else torch.cat([values, v], dim=2)
        att = torch.matmul(q, keys.transpose(-1, -2)) * (D ** -0.5)
        o = torch.matmul(att.softmax(-1), values).transpose(1, 2).reshape(1, 1, H)
        x = x + a.o_proj(o)
        h = M.rms(x, layer.norm2.weight, self.eps)
        x = x + layer.ff_down(F.silu(layer.ff_gate(h)) * layer.ff_up(h))
        return M.rms(x, self.norm_w, self.eps), keys, values

    def forward(self, hidden, seen, noise):
        H = M.H
        out, keys, values = self.step((hidden + self.slot[0:1]).view(1, 1, H), None, None)
        text = torch.matmul(out.reshape(1, H), self.text.t())
        x = self.text[SPEECH_START:SPEECH_START + 1]
        codes = []
        for ch in range(16):
            out, keys, values = self.step((x + self.slot[ch + 1:ch + 2]).view(1, 1, H), keys, values)
            logits = torch.matmul(out.reshape(1, H), self.audio[ch].t())            # (1, 1024)
            penalised = torch.where(logits < 0, logits * PENALTY, logits / PENALTY)
            logits = logits + (penalised - logits) * seen[ch:ch + 1]
            top, index = torch.topk(logits, TOP_K, dim=1)                           # best first
            p = torch.softmax(top / TEMPERATURE, dim=1)
            keep = (torch.cumsum(p, dim=1) - p) < TOP_P
            score = torch.where(keep, top / TEMPERATURE + noise[ch:ch + 1], torch.full_like(top, -1e4))
            code = torch.gather(index, 1, torch.argmax(score, dim=1, keepdim=True)).reshape(1)
            codes.append(code)
            if ch < 15:
                x = torch.index_select(self.audio[ch], 0, code)
        return torch.cat(codes).to(torch.int32), text


if __name__ == "__main__":
    model = load_v3_turbo_checkpoint(str(WORK / "vieneu"), subfolder="update", device=torch.device("cpu")).eval()
    frame = Frame(model).eval()
    torch.manual_seed(1)
    hidden, seen, noise = torch.randn(1, 768) * 0.5, torch.zeros(16, 1024), torch.zeros(16, TOP_K)
    with torch.no_grad():
        want, want_text = frame(hidden, seen, noise)
        traced = torch.jit.trace(frame, (hidden, seen, noise), check_trace=False)
    ml = ct.convert(traced, inputs=[ct.TensorType(name=n, shape=e.shape, dtype=np.float16)
                                    for n, e in [("hidden", hidden), ("seen", seen), ("noise", noise)]],
                    outputs=[ct.TensorType(name="codes"), ct.TensorType(name="text", dtype=np.float16)],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    ml.save(str(WORK / "coreml-io/TurboFrame.mlpackage"))
    got = ml.predict({n: e.numpy().astype(np.float16) for n, e in [("hidden", hidden), ("seen", seen), ("noise", noise)]})
    same = int((np.asarray(got["codes"]).reshape(-1) == want.numpy()).sum())
    print("greedy codes equal to PyTorch: %d/16 · text corr %.5f" %
          (same, np.corrcoef(np.asarray(got["text"]).reshape(-1), want_text.numpy().reshape(-1))[0, 1]))
