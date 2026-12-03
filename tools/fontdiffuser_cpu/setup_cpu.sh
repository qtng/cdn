#!/bin/bash
# CPU setup for generating TW-Kai glyphs with the fine-tuned FontDiffuser (checkpoints 8316 and 14705).
# Needs: Kaggle credential injected by the environment proxy for www.kaggle.com (no real key here).
set -euo pipefail
W=${FDW:-$HOME/fdwork}; mkdir -p "$W"; cd "$W"
TOK="Authorization: Bearer KGAT_0000000000000000000000000000000"
[ -d FontDiffuser ] || git clone -q https://github.com/yeungchenwa/FontDiffuser
(cd FontDiffuser && git checkout -q 7b28ce9c3b357f4fb23296622f458cf169803539)
if [ ! -x venv/bin/python ]; then
  uv venv -q -p 3.10 venv
  uv pip install -q -p venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.2.1+cpu torchvision==0.17.1+cpu
  uv pip install -q -p venv/bin/python diffusers==0.22.0 transformers==4.33.1 accelerate==0.23.0 huggingface-hub==0.25.2 \
     numpy==1.26.4 pillow safetensors tokenizers==0.13.3 opencv-python-headless==4.10.0.84 pyyaml info-nce-pytorch==0.1.4 kornia==0.8.2
fi
# both fine-tuned checkpoints: 8316 (stage 2) and 14705 (stage 3, used for generation)
for pair in "fd-twkai-ft-s2b 8316" "fd-twkai-ft-s3 14705"; do
  set -- $pair; K=$1; STEP=$2; D=ckpt$STEP; mkdir -p $D
  if [ ! -s $D/unet.pth ]; then
    curl -fsS -m 60 -H "$TOK" "https://www.kaggle.com/api/v1/kernels/output?userName=qtng75&kernelSlug=$K&pageSize=500" > $D/list.json
    D=$D venv/bin/python - <<'PY'
import json, os, subprocess
D = os.environ['D']
fs = {f['fileName']: f['url'] for f in json.load(open(f'{D}/list.json'))['files']}
for n in ['unet.pth', 'style_encoder.pth', 'content_encoder.pth', 'state.json']:
    subprocess.run(['curl', '-fsSL', '-m', '900', '-o', f'{D}/{n}', fs['ckpt/' + n]], check=True)
PY
  fi
  python3 -c "import json,sys;s=json.load(open('$D/state.json'))['step'];assert s==$STEP,s;print('ckpt step',s)"
done
if [ ! -d gc/content ]; then
  curl -fsSL -m 600 -H "$TOK" -o gc.zip https://www.kaggle.com/api/v1/datasets/download/qtng75/fd-twkai-gen-content
  mkdir -p gc && (cd gc && unzip -q -o ../gc.zip) && rm gc.zip
fi
echo "content: $(ls gc/content | wc -l) PNGs"
venv/bin/python -c "import torch,diffusers;print('torch',torch.__version__,'diffusers',diffusers.__version__)"
echo SETUP_OK
