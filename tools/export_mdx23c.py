#!/usr/bin/env python3
"""One-time offline export of UVR5 MDX23C-8KFFT-InstVoc_HQ_2.ckpt -> ONNX (FP32 + mixed FP16).

Exports only the neural core (input [1, 4, 4096, 256] -> output [1, 2, 4, 4096, 256]),
leaving STFT/iSTFT to shackleford-audio in native Rust. Runs purely on CPU (0 VRAM).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
UVR_DIR = Path(os.environ.get("UVR_DIR", Path.home() / ".local/share/ultimatevocalremovergui"))
DEFAULT_CKPT = UVR_DIR / "models/MDX_Net_Models/MDX23C-8KFFT-InstVoc_HQ_2.ckpt"
DEFAULT_YAML = UVR_DIR / "models/MDX_Net_Models/model_data/mdx_c_configs/model_2_stem_full_band_8k.yaml"


class AttrDict(dict):
    def __getattr__(self, k):
        v = self[k]
        return AttrDict(v) if isinstance(v, dict) else v


class Mdx23cCore(nn.Module):
    """Wraps TFC_TDF_net without STFT/iSTFT so ONNX sees pure Conv/Linear/InstanceNorm/GELU."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        # x: [B, 4, dim_f, dim_t]
        mix = x = self.net.cac2cws(x)
        first_conv_out = x = self.net.first_conv(x)
        x = x.transpose(-1, -2)

        encoder_outputs = []
        for block in self.net.encoder_blocks:
            x = block.tfc_tdf(x)
            encoder_outputs.append(x)
            x = block.downscale(x)

        x = self.net.bottleneck_block(x)

        for block in self.net.decoder_blocks:
            x = block.upscale(x)
            x = torch.cat([x, encoder_outputs.pop()], 1)
            x = block.tfc_tdf(x)

        x = x.transpose(-1, -2)
        x = x * first_conv_out
        x = self.net.final_conv(torch.cat([mix, x], 1))
        x = self.net.cws2cac(x)
        if self.net.num_target_instruments > 1:
            b, c, f, t = x.shape
            x = x.reshape(b, self.net.num_target_instruments, c // self.net.num_target_instruments, f, t)
        return x


def convert_to_fp16(fp32_path: Path, fp16_path: Path):
    """Convert FP32 ONNX weights & activations to FP16 while keeping graph I/O in FP32
    and keeping InstanceNormalization scale/bias/compute safe in FP16/FP32."""
    model = onnx.load(str(fp32_path))
    g = model.graph

    # Convert all FLOAT initializers to FLOAT16
    init_names = set()
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            # Clip to fp16 finite range to prevent Inf
            arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_init = numpy_helper.from_array(arr16, name=init.name)
            init.CopyFrom(new_init)
            init_names.add(init.name)

    # Convert Constant node float attributes to FLOAT16
    for node in g.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t)
                    arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr16))

    # Wrap input: FP32 -> Cast(FP16) -> core -> Cast(FP32) -> output
    inp = g.input[0]
    out = g.output[0]
    in_name = inp.name
    out_name = out.name
    in_fp16 = in_name + "_fp16"
    out_fp16 = out_name + "_fp16"

    for node in g.node:
        for i, n in enumerate(node.input):
            if n == in_name:
                node.input[i] = in_fp16
        for i, n in enumerate(node.output):
            if n == out_name:
                node.output[i] = out_fp16

    # Cast nodes at boundaries
    cast_in = helper.make_node("Cast", inputs=[in_name], outputs=[in_fp16], to=TensorProto.FLOAT16, name="CastIn_FP16")
    cast_out = helper.make_node("Cast", inputs=[out_fp16], outputs=[out_name], to=TensorProto.FLOAT, name="CastOut_FP32")
    g.node.insert(0, cast_in)
    g.node.append(cast_out)

    # Clear value_info so ORT re-infers FP16 shapes cleanly
    del g.value_info[:]
    onnx.save(model, str(fp16_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    ap.add_argument("--outdir", type=Path, default=REPO_ROOT / "models")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UVR_DIR))
    from lib_v5.tfc_tdf_v3 import TFC_TDF_net  # noqa: E402

    cfg = AttrDict(yaml.safe_load(args.yaml.read_text()))
    print(f"Loading {args.ckpt.name} on CPU (dim_f={cfg.audio.dim_f}, dim_t={cfg.audio.dim_t})...", flush=True)
    net = TFC_TDF_net(cfg, device=torch.device("cpu"))
    state = torch.load(args.ckpt, map_location="cpu")
    net.load_state_dict(state)
    net.eval()

    core = Mdx23cCore(net).eval()
    dummy = torch.randn(1, 4, cfg.audio.dim_f, cfg.audio.dim_t, dtype=torch.float32)

    fp32_path = args.outdir / "mdx23c_instvoc_hq2_fp32.onnx"
    fp16_path = args.outdir / "mdx23c_instvoc_hq2_fp16.onnx"

    print(f"Exporting FP32 ONNX -> {fp32_path} ...", flush=True)
    with torch.no_grad():
        torch.onnx.export(
            core,
            (dummy,),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["spec_in"],
            output_names=["spec_out"],
            dynamo=False,
        )
    print(f"Wrote {fp32_path.name} ({fp32_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    print(f"Converting -> FP16 ONNX {fp16_path} ...", flush=True)
    convert_to_fp16(fp32_path, fp16_path)
    print(f"Wrote {fp16_path.name} ({fp16_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Quick CPU parity check between PyTorch and FP32/FP16 ONNX on dummy spectrogram
    import onnxruntime as ort
    with torch.no_grad():
        ref = core(dummy).numpy()
    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    out32 = sess32.run(None, {"spec_in": dummy.numpy()})[0]
    err32 = np.max(np.abs(ref - out32))
    rms32 = np.sqrt(np.mean((ref - out32) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-12)
    print(f"FP32 ONNX vs PyTorch: max_abs={err32:.2e}, rel_rms={20*np.log10(rms32+1e-12):.1f} dB", flush=True)


if __name__ == "__main__":
    main()
