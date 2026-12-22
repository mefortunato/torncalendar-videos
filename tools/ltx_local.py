"""Make photographic video clips on this machine's CPU with LTX-Video 2B (distilled).

No GPU, no outside service and no quota. Run it with the venv from setup_local.sh:
    <models>/venv/bin/python tools/ltx_local.py --models <models> --jobs jobs.json

jobs.json is a list of {"prompt", "out", "seconds" (2-5), "seed" (optional)}.
A 4 s clip takes about 4 minutes on 4 cores and needs about 8 GB of RAM, so run
all clips in ONE call (the models load once) and nothing heavy beside it.
Clips are rendered at 512x896, 24 fps, then scaled to 1080x1920, 30 fps, silent.

Prints one JSON line per clip as it finishes. Exit 0 = all written, 2 = some or
all failed (clips already reported as ok are usable).
"""
import argparse
import gc
import json
import subprocess
import sys
import time

import torch

SIGMAS = [1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725]  # 0.9.8 distilled schedule
LAYER = {"attn_q": "0.SelfAttention.q", "attn_k": "0.SelfAttention.k", "attn_v": "0.SelfAttention.v",
         "attn_o": "0.SelfAttention.o", "attn_rel_b": "0.SelfAttention.relative_attention_bias",
         "attn_norm": "0.layer_norm", "ffn_gate": "1.DenseReluDense.wi_0", "ffn_up": "1.DenseReluDense.wi_1",
         "ffn_down": "1.DenseReluDense.wo", "ffn_norm": "1.layer_norm"}


def encode(root, prompts):
    """T5 text encoding. Tensors are unpacked one at a time to bf16: the stock GGUF
    loader expands the whole model to 19 GB and runs this machine out of memory."""
    from gguf import GGUFReader, dequantize
    from transformers import AutoTokenizer, T5Config, T5EncoderModel
    with torch.device("meta"):
        model = T5EncoderModel(T5Config.from_pretrained(f"{root}/text_encoder"))
    sd = {}
    for t in GGUFReader(f"{root}/t5-q8.gguf").tensors:
        n = t.name.split(".")
        if n[0] == "token_embd":
            key = "shared.weight"
        elif n[1] == "output_norm":
            key = "encoder.final_layer_norm.weight"
        else:
            key = f"encoder.block.{n[2]}.layer.{LAYER[n[3]]}.weight"
        sd[key] = torch.from_numpy(dequantize(t.data, t.tensor_type).copy()).to(torch.bfloat16)
    sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
    model.load_state_dict(sd, assign=True)
    tok = AutoTokenizer.from_pretrained(f"{root}/tokenizer")
    out = []
    with torch.no_grad():
        for p in prompts:
            x = tok([p], padding="max_length", max_length=128, truncation=True, return_tensors="pt")
            out.append((model(x.input_ids, attention_mask=x.attention_mask)[0], x.attention_mask))
    return out


def pipeline(root):
    import diffusers.pipelines.ltx.pipeline_ltx as mod
    from diffusers import (AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXPipeline,
                           LTXVideoTransformer3DModel)

    def steps(scheduler, n, device, *a, **k):  # the pipeline cannot take a custom schedule itself
        scheduler.set_timesteps(sigmas=SIGMAS, device=device)
        return scheduler.timesteps, len(scheduler.timesteps)
    mod.retrieve_timesteps = steps
    f = f"{root}/2b.safetensors"
    vae = AutoencoderKLLTXVideo.from_single_file(f, torch_dtype=torch.bfloat16)
    vae.enable_tiling()
    pipe = LTXPipeline(FlowMatchEulerDiscreteScheduler(shift=1.0, use_dynamic_shifting=False), vae, None, None,
                       LTXVideoTransformer3DModel.from_single_file(f, torch_dtype=torch.bfloat16))
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--jobs", required=True)
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    root = f"{a.models}/ltx"
    from diffusers.utils import export_to_video
    embeds = encode(root, [j["prompt"] for j in jobs])
    gc.collect()
    pipe, bad = pipeline(root), 0
    for j, (e, m) in zip(jobs, embeds):
        t0 = time.time()
        try:
            sec = max(2.0, min(float(j.get("seconds", 4)), 5.0))
            frames = 8 * -(-round(sec * 24) // 8) + 1  # the model needs 8n+1 frames
            seed = int(j.get("seed", time.time_ns() % 2**31))
            video = pipe(prompt_embeds=e, prompt_attention_mask=m, width=512, height=896, num_frames=frames,
                         frame_rate=24, guidance_scale=1.0, decode_timestep=0.05, decode_noise_scale=0.025,
                         generator=torch.Generator().manual_seed(seed)).frames[0]
            raw = j["out"] + ".raw.mp4"
            export_to_video(video, raw, fps=24)
            vf = ("scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,"
                  "unsharp=5:5:0.4,fps=30,noise=alls=6:allf=t,format=yuv420p")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-t", str(sec), "-vf", vf, "-an",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", j["out"]], check=True)
            print(json.dumps({"ok": True, "out": j["out"], "duration_s": sec, "seed": seed,
                              "gen_s": round(time.time() - t0)}), flush=True)
        except Exception as ex:
            bad += 1
            print(json.dumps({"ok": False, "out": j.get("out"), "error": str(ex)[:300]}), flush=True)
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
