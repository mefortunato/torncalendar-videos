#!/usr/bin/env python3
"""Make one photographic video clip with the free LTX-Video Space on Hugging Face.

Usage:
    python3 tools/ltx_clip.py --prompt "..." --out shot1.mp4 [--seconds 5] [--seed 123]

The clip comes back from the Space at 704x1216, silent. This script scales and
crops it to 1080x1920, trims it to --seconds, adds light film grain and writes
an H.264 MP4 at 30 fps with no audio track, ready to drop into the timeline in
place of a rendered slide.

Auth: the cloud environment's network proxy adds the Hugging Face token to
requests to the Space's host (a network secret saved for
lightricks-ltx-video-distilled.hf.space), so the placeholder below is never a
real token. Without that secret the Space treats the call as anonymous and
usually refuses it for lack of free GPU quota.

Exit codes: 0 = clip written; 3 = ZeroGPU quota used up (do not retry today);
2 = any other failure. On any non-zero exit, use the rendered slide instead.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time

SPACE = "Lightricks/ltx-video-distilled"
NEGATIVE = ("worst quality, inconsistent motion, blurry, jittery, distorted, "
            "text, letters, words, captions, watermark, logo, cartoon, "
            "illustration, modern objects, deformed hands, distorted faces")


def generate(prompt, seconds, seed):
    from gradio_client import Client
    client = Client(SPACE, verbose=False,
                    headers={"Authorization": "Bearer hf_proxyinjected"})
    result = client.predict(
        prompt=prompt, negative_prompt=NEGATIVE,
        input_image_filepath=None, input_video_filepath=None,
        height_ui=1216, width_ui=704, mode="text-to-video",
        duration_ui=seconds, ui_frames_to_use=9,
        seed_ui=seed if seed is not None else 42,
        randomize_seed=seed is None, ui_guidance_scale=1,
        improve_texture_flag=True, api_name="/text_to_video")
    video = result[0]["video"] if isinstance(result[0], dict) else result[0]
    return video, result[1]


def finish(src, out, seconds):
    vf = ("scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
          "crop=1080:1920,fps=30,noise=alls=6:allf=t,format=yuv420p")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", str(seconds),
                    "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", out], check=True)
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", out],
        check=True, capture_output=True, text=True).stdout.strip())
    if dur < 2.0:
        raise RuntimeError(f"clip too short ({dur:.2f} s)")
    return dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    seconds = max(2.0, min(a.seconds, 5.0))

    last = None
    for attempt in (1, 2):
        t0 = time.time()
        try:
            raw, seed = generate(a.prompt, seconds, a.seed)
            with tempfile.TemporaryDirectory() as tmp:
                local = shutil.copy(raw, f"{tmp}/raw.mp4")
                dur = finish(local, a.out, seconds)
            print(json.dumps({"ok": True, "out": a.out, "duration_s": round(dur, 2),
                              "seed": seed, "gen_s": round(time.time() - t0, 1)}))
            return 0
        except Exception as e:  # gradio_client raises AppError and others
            last = str(e)
            if "ZeroGPU quota" in last or "exceeded your GPU quota" in last:
                print(json.dumps({"ok": False, "reason": "quota", "error": last[:300]}))
                return 3
            if attempt == 1:
                time.sleep(20)
    print(json.dumps({"ok": False, "reason": "error", "error": (last or "")[:300]}))
    return 2


if __name__ == "__main__":
    sys.exit(main())
