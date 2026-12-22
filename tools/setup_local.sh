#!/bin/bash
# Prepare local (no GPU, no outside service) video and voice models for one run.
# Usage: bash tools/setup_local.sh <models dir> [video] [voice]     (default: both)
# Downloads about 11.5 GB for video and 4.5 GB for voice. The models dir must be outside the repo.
set -euo pipefail
M=${1:?models dir}; shift; WHAT="${*:-video voice}"; H=https://huggingface.co
mkdir -p "$M"
if [ ! -x "$M/venv/bin/python" ]; then python3 -m venv "$M/venv"; fi
"$M/venv/bin/pip" -q install --disable-pip-version-check torch==2.16.0 torchaudio --index-url https://download.pytorch.org/whl/cpu
"$M/venv/bin/pip" -q install --disable-pip-version-check diffusers==0.36.0 transformers==4.57.3 qwen-tts \
  accelerate sentencepiece protobuf gguf imageio imageio-ffmpeg soundfile faster-whisper praat-parselmouth
get() { if [ ! -s "$2" ]; then mkdir -p "$(dirname "$2")"; curl -sSfL --retry 3 -o "$2.part" "$1"; mv "$2.part" "$2"; fi; }
pids=()
case " $WHAT " in *" video "*)
  L=$H/Lightricks/LTX-Video/resolve/main
  get $L/ltxv-2b-0.9.8-distilled.safetensors "$M/ltx/2b.safetensors" & pids+=($!)
  get $H/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q8_0.gguf "$M/ltx/t5-q8.gguf" & pids+=($!)
  get $L/text_encoder/config.json "$M/ltx/text_encoder/config.json" & pids+=($!)
  for f in tokenizer_config.json spiece.model special_tokens_map.json added_tokens.json; do
    get $L/tokenizer/$f "$M/ltx/tokenizer/$f" & pids+=($!); done ;;
esac
case " $WHAT " in *" voice "*)
  "$M/venv/bin/python" -c "from huggingface_hub import snapshot_download as d; import sys; d('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir=sys.argv[1])" "$M/qwen-tts-base" >/dev/null 2>&1 & pids+=($!) ;;
esac
for p in "${pids[@]}"; do wait "$p"; done
echo "ready: $M ($WHAT)"
