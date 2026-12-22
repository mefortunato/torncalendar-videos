"""Narrate a whole script in one natural take with Qwen3-TTS 1.7B (Apache 2.0), on CPU.

    <models>/venv/bin/python tools/narrate.py --models <models> --script beats.json \
        --voice storyteller --out voice.wav [--takes 3]

beats.json is a list of strings, one per beat, numbers and years spelled as words.
All beats are read in a single pass, so the melody carries across sentences instead
of restarting at every beat. Several takes are made; takes that drop or change words
are thrown out and the liveliest remaining one (widest pitch range) is kept.

Voices are tools/voices/<name>.flac with the words spoken in <name>.txt. Both are
invented voices designed with a text description; they clone no real person.

Writes <out> (24 kHz mono, ends trimmed) and <out>.json: {"words": [[word, start,
end]], "takes": [...], "best": n}. Words are as Whisper heard them; map them onto the
script for captions. About 3 s of compute per second of speech per take on 4 cores.
Exit 0 = good take written, 2 = no take passed (the best one is still written).
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

NUM = set("""zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million
billion first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth
fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth percent""".split())


def plain(text):
    """Lowercase words without number words, which Whisper writes as digits."""
    words = re.sub(r"[^a-z ]", "", re.sub(r"[-–—/]", " ", text.lower())).split()
    return [w for w in words if w not in NUM and w not in ("st", "nd", "rd", "th", "and")]


def liveliness(wav):
    import parselmouth
    f = parselmouth.Sound(wav).to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=450).selected_array["frequency"]
    st = 12 * np.log2(f[f > 0] / np.median(f[f > 0]))
    return round(float(np.percentile(st, 95) - np.percentile(st, 5)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--voice", default="storyteller")
    ap.add_argument("--out", required=True)
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import torch
    from faster_whisper import WhisperModel
    from qwen_tts import Qwen3TTSModel
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", a.voice)
    script = " ".join(s.strip() for s in json.load(open(a.script)))
    want = plain(script)
    tts = Qwen3TTSModel.from_pretrained(f"{a.models}/qwen-tts-base", device_map="cpu", dtype=torch.bfloat16)
    prompt = tts.create_voice_clone_prompt(ref_audio=sf.read(base + ".flac", dtype="float32"),
                                           ref_text=open(base + ".txt").read().strip())
    asr = WhisperModel("small.en", device="cpu", compute_type="int8")
    takes = []
    for n in range(a.takes):
        t0 = time.time()
        torch.manual_seed(a.seed + n)
        wav, sr = tts.generate_voice_clone(text=script, language="English", voice_clone_prompt=prompt)
        path = f"{a.out}.take{n}.wav"
        sf.write(path + ".raw.wav", wav[0], sr)
        trim = "silenceremove=start_periods=1:start_threshold=-45dB,areverse"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path + ".raw.wav", "-af",
                        f"{trim},{trim},highpass=f=60", "-ar", "24000", "-ac", "1", path], check=True)
        os.remove(path + ".raw.wav")
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ar", "16000", "-ac", "1", "-f", "f32le", "-"],
                             check=True, capture_output=True).stdout
        segs, _ = asr.transcribe(np.frombuffer(pcm, np.float32), word_timestamps=True, beam_size=5)
        words = [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in segs for w in s.words]
        heard = " ".join(w[0] for w in words)
        gaps = [words[i + 1][1] - words[i][2] for i in range(len(words) - 1)]
        takes.append({"take": n, "path": path, "duration_s": round(sf.info(path).duration, 2),
                      "match": round(difflib.SequenceMatcher(None, want, plain(heard)).ratio(), 3),
                      "pitch_range_st": liveliness(path), "longest_pause_s": round(max(gaps or [0]), 2),
                      "heard": heard, "words": words, "gen_s": round(time.time() - t0)})
        print(json.dumps({k: v for k, v in takes[-1].items() if k != "words"}), flush=True)
    good = [t for t in takes if t["match"] >= 0.94 and t["longest_pause_s"] < 1.5]
    best = max(good, key=lambda t: t["pitch_range_st"]) if good else max(takes, key=lambda t: t["match"])
    subprocess.run(["cp", best["path"], a.out], check=True)
    json.dump({"words": best["words"], "best": best["take"],
               "takes": [{k: v for k, v in t.items() if k != "words"} for t in takes]},
              open(a.out + ".json", "w"), indent=1)
    print(json.dumps({"ok": bool(good), "best": best["take"], "out": a.out}))
    return 0 if good else 2


if __name__ == "__main__":
    sys.exit(main())
