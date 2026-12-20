#!/usr/bin/env python3
"""Export RVC shared models (HuBERT v2/v1, RMVPE) and any voice .pth -> ONNX for shackleford-rvc.

Runs purely on CPU (0 VRAM). Outputs live in <repo>/models/rvc/ by default.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

REPO_ROOT = Path(__file__).resolve().parent.parent
RVC_DIR = Path(os.environ.get("RVC_DIR", Path.home() / "Work/RVC-WebUI"))
DEFAULT_OUT = REPO_ROOT / "models/rvc"


def _dynamic_attention(self, query, key, value, mask=None):
    """ONNX-safe dynamic-T exact replacement for RVC MultiHeadAttention.attention.

    Avoids the Python `int(length)` padding/reshape in upstream `attentions.py` that bakes the
    dummy trace length into the exported ONNX graph, while remaining mathematically identical
    to the original windowed relative-position attention for every sequence length T >= 1.
    """
    b, d, t_s = key.shape
    t_t = query.shape[2]
    query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
    key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
    value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

    scale = 1.0 / math.sqrt(self.k_channels)
    q_scaled = query * scale
    scores = torch.matmul(q_scaled, key.transpose(-2, -1))

    if self.window_size is not None:
        w = int(self.window_size)
        win_len = 2 * w + 1
        # Relative keys: [B, H, T, 2W+1] -> pad 1 zero col -> gather by (j - i + W)
        rel_k = torch.matmul(q_scaled, self.emb_rel_k.unsqueeze(0).transpose(-2, -1))
        rel_k_pad = F.pad(rel_k, (0, 1))
        pos = torch.arange(t_s, device=query.device, dtype=torch.long)
        rel = pos.unsqueeze(0) - pos.unsqueeze(1) + w  # [T, T], j - i + W
        valid = (rel >= 0) & (rel < win_len)
        idx = torch.where(valid, rel, torch.full_like(rel, win_len))
        idx = idx.unsqueeze(0).unsqueeze(0).expand(b, self.n_heads, t_s, t_s)
        scores = scores + torch.gather(rel_k_pad, dim=-1, index=idx)

    if self.proximal_bias:
        r = torch.arange(t_s, device=scores.device, dtype=scores.dtype)
        diff = r.unsqueeze(0) - r.unsqueeze(1)
        scores = scores + (-torch.log1p(torch.abs(diff))).unsqueeze(0).unsqueeze(0)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e4)
        if self.block_length is not None:
            block_mask = torch.ones_like(scores).triu(-self.block_length).tril(self.block_length)
            scores = scores.masked_fill(block_mask == 0, -1e4)

    p_attn = F.softmax(scores, dim=-1)
    p_attn = self.drop(p_attn)
    output = torch.matmul(p_attn, value)

    if self.window_size is not None:
        w = int(self.window_size)
        win_len = 2 * w + 1
        # Relative values: pad 1 zero col on p_attn -> gather j = i + (k - W)
        p_pad = F.pad(p_attn, (0, 1))
        pos = torch.arange(t_s, device=query.device, dtype=torch.long)
        offs = torch.arange(-w, w + 1, device=query.device, dtype=torch.long)
        j_mat = pos.unsqueeze(1) + offs.unsqueeze(0)  # [T, 2W+1]
        j_valid = (j_mat >= 0) & (j_mat < t_s)
        j_idx = torch.where(j_valid, j_mat, torch.full_like(j_mat, t_s))
        j_idx = j_idx.unsqueeze(0).unsqueeze(0).expand(b, self.n_heads, t_s, win_len)
        rel_w = torch.gather(p_pad, dim=-1, index=j_idx)
        output = output + torch.matmul(rel_w, self.emb_rel_v.unsqueeze(0))

    output = output.transpose(2, 3).contiguous().view(b, d, t_t)
    return output, p_attn


def _patch_attentions_for_onnx():
    from infer.module.attentions import MultiHeadAttention
    MultiHeadAttention.attention = _dynamic_attention


class HubertV2Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        # audio: [1, T] float32 @ 16kHz -> [1, frames, 768]
        return self.model(input_values=audio, attention_mask=None, output_hidden_states=False, return_dict=True).last_hidden_state


class HubertV1Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        out = self.model(input_values=audio, attention_mask=None, output_hidden_states=True, return_dict=True)
        return self.model.final_proj(out.hidden_states[9])


class SynthF0OnnxWrapper(nn.Module):
    """Wraps SynthesizerTrnMs{768,256}NSFsid.infer with deterministic external noise input."""
    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, pitch, pitchf, sid, rnd):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
        o = self.net_g.dec(z * x_mask, pitchf, g=g)
        return o


class SynthNoF0OnnxWrapper(nn.Module):
    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, sid, rnd):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
        o = self.net_g.dec(z * x_mask, g=g)
        return o


def export_shared(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RVC_DIR))
    os.chdir(RVC_DIR)

    # 1. HuBERT v2 & v1
    hubert_v2 = outdir / "hubert_v2.onnx"
    hubert_v1 = outdir / "hubert_v1.onnx"
    if not hubert_v2.is_file() or not hubert_v1.is_file():
        from infer.hubert import load_hubert_model
        m = load_hubert_model(torch.device("cpu"), is_half=False)
        dummy = torch.randn(1, 32000, dtype=torch.float32)
        if not hubert_v2.is_file():
            print("Exporting HuBERT v2 ->", hubert_v2, flush=True)
            wrap = HubertV2Wrapper(m).eval()
            with torch.no_grad():
                torch.onnx.export(
                    wrap,
                    (dummy,),
                    str(hubert_v2),
                    input_names=["audio"],
                    output_names=["feats"],
                    dynamic_axes={"audio": {1: "samples"}, "feats": {1: "frames"}},
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )
            print(f"  wrote {hubert_v2.name} ({hubert_v2.stat().st_size / 1e6:.1f} MB)", flush=True)
        if not hubert_v1.is_file():
            print("Exporting HuBERT v1 ->", hubert_v1, flush=True)
            wrap1 = HubertV1Wrapper(m).eval()
            with torch.no_grad():
                torch.onnx.export(
                    wrap1,
                    (dummy,),
                    str(hubert_v1),
                    input_names=["audio"],
                    output_names=["feats"],
                    dynamic_axes={"audio": {1: "samples"}, "feats": {1: "frames"}},
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )
            print(f"  wrote {hubert_v1.name} ({hubert_v1.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 2. RMVPE (mel [1, 128, T_pad] -> salience [1, T_pad, 360]) + save exact librosa mel_basis
    rmvpe_onnx = outdir / "rmvpe.onnx"
    if not rmvpe_onnx.is_file():
        from infer.rmvpe import E2E, MelSpectrogram
        print("Exporting RMVPE ->", rmvpe_onnx, flush=True)
        model = E2E(4, 1, (2, 2))
        model.load_state_dict(torch.load(RVC_DIR / "assets/rmvpe/rmvpe.pt", map_location="cpu"))
        model.eval()
        dummy_mel = torch.randn(1, 128, 128, dtype=torch.float32)
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_mel,),
                str(rmvpe_onnx),
                input_names=["mel"],
                output_names=["salience"],
                dynamic_axes={"mel": {2: "frames"}, "salience": {1: "frames"}},
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        print(f"  wrote {rmvpe_onnx.name} ({rmvpe_onnx.stat().st_size / 1e6:.1f} MB)", flush=True)
        # Save exact mel filterbank [128, 513] f32 binary so Rust uses bit-identical Slaney mel weights!
        mel_ext = MelSpectrogram(False, 128, 16000, 1024, 160, None, 30, 8000)
        basis = mel_ext.mel_basis.detach().cpu().numpy().astype(np.float32)
        basis_path = outdir / "rmvpe_mel_basis_128x513.f32"
        basis.tofile(basis_path)
        print(f"  wrote {basis_path.name} shape={basis.shape}", flush=True)


def export_voice(pth_path: Path, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RVC_DIR))
    os.chdir(RVC_DIR)
    _patch_attentions_for_onnx()
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    cpt = torch.load(pth_path, map_location="cpu")
    version = cpt.get("version", "v1")
    if_f0 = int(cpt.get("f0", 1))
    cfg = list(cpt["config"])
    tgt_sr = int(cfg[-1])
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]
    feat_dim = 768 if version == "v2" else 256
    inter_channels = int(cfg[2])

    cls_map = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }
    net_g = cls_map[(version, if_f0)](*cfg, is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    net_g.remove_weight_norm()

    stem = pth_path.stem
    onnx_path = outdir / f"{stem}.onnx"
    meta_path = outdir / f"{stem}.rvc.json"

    T = 200
    phone = torch.randn(1, T, feat_dim, dtype=torch.float32)
    phone_lengths = torch.tensor([T], dtype=torch.int64)
    sid = torch.tensor([0], dtype=torch.int64)
    rnd = torch.randn(1, inter_channels, T, dtype=torch.float32)

    print(f"Exporting voice {pth_path.name} ({version}, f0={if_f0}, sr={tgt_sr}) -> {onnx_path.name} ...", flush=True)
    with torch.no_grad():
        if if_f0 == 1:
            wrap = SynthF0OnnxWrapper(net_g).eval()
            pitch = torch.randint(1, 200, (1, T), dtype=torch.int64)
            pitchf = torch.rand(1, T, dtype=torch.float32) * 300.0 + 80.0
            torch.onnx.export(
                wrap,
                (phone, phone_lengths, pitch, pitchf, sid, rnd),
                str(onnx_path),
                input_names=["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"],
                output_names=["audio"],
                dynamic_axes={
                    "phone": {1: "frames"},
                    "pitch": {1: "frames"},
                    "pitchf": {1: "frames"},
                    "rnd": {2: "frames"},
                    "audio": {2: "samples"},
                },
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        else:
            wrap = SynthNoF0OnnxWrapper(net_g).eval()
            torch.onnx.export(
                wrap,
                (phone, phone_lengths, sid, rnd),
                str(onnx_path),
                input_names=["phone", "phone_lengths", "sid", "rnd"],
                output_names=["audio"],
                dynamic_axes={
                    "phone": {1: "frames"},
                    "rnd": {2: "frames"},
                    "audio": {2: "samples"},
                },
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )

    meta = {
        "name": stem,
        "onnx": onnx_path.name,
        "version": version,
        "f0": if_f0,
        "tgt_sr": tgt_sr,
        "feat_dim": feat_dim,
        "inter_channels": inter_channels,
        "source_pth": str(pth_path.resolve()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  wrote {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) + {meta_path.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", action="store_true", help="Export HuBERT v2 and RMVPE")
    ap.add_argument("--voice", type=Path, help="Export a voice .pth checkpoint to ONNX")
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if args.shared:
        export_shared(args.outdir)
    if args.voice:
        export_voice(args.voice, args.outdir / "voices")


if __name__ == "__main__":
    main()
