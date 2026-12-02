#!/bin/bash
# One-time setup on the Mac: Python env, FontDiffuser code, pretrained weights, fonts. Everything from public sources.
if [ -n "$ZSH_VERSION" ] || [ "${BASH_SOURCE[0]}" != "$0" ]; then
  echo "Bitte mit 'bash setup.sh' ausführen, nicht mit '. setup.sh' oder 'source'."; return 1 2>/dev/null || exit 1
fi
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
echo "working in: $(pwd)"
PY=""
for v in 3.12 3.11; do
  command -v pyenv >/dev/null && p=$(pyenv root)/versions/$(pyenv versions --bare | grep -E "^$v(\.|$)" | tail -1)/bin/python3 && [ -x "$p" ] && PY=$p && break
  command -v python$v >/dev/null && python$v --version >/dev/null 2>&1 && PY=$(command -v python$v) && break
done
if [ -z "$PY" ]; then
  echo "Python 3.12 oder 3.11 nicht gefunden (PyTorch unterstützt neuere Versionen evtl. noch nicht). Z. B.: pyenv install 3.12"; exit 1
fi
echo "python: $PY $($PY --version)"
[ -d env ] || $PY -m venv env
. env/bin/activate
pip install -q --upgrade pip
pip install -q torch torchvision diffusers pygame opencv-python-headless pyyaml fonttools pillow numpy
[ -d FontDiffuser ] || git clone -q https://github.com/yeungchenwa/FontDiffuser
(cd FontDiffuser && git checkout -q 7b28ce9c3b357f4fb23296622f458cf169803539)
mkdir -p ckpt fonts
for f in unet.pth style_encoder.pth content_encoder.pth; do
  [ -s ckpt/$f ] || curl -fsSL -o ckpt/$f https://huggingface.co/spaces/yeungchenwa/FontDiffuser-Gradio/resolve/main/ckpt/$f
done
[ -s RealESRGAN_x4plus.pth ] || curl -fsSL -o RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
if [ ! -s fonts/TW-Kai.ttf ]; then
  curl -fsSL -o fonts/kai.zip https://data.cns11643.gov.tw/opendata/Fonts_Kai.zip
  (cd fonts && unzip -o -q -j kai.zip '*.ttf' && rm kai.zip)
fi
if [ ! -s fonts/Jigmo.ttf ]; then
  curl -fsSL -o fonts/jigmo.zip https://kamichikoichi.github.io/jigmo/Jigmo-20250912.zip
  (cd fonts && unzip -o -q -j jigmo.zip '*.ttf' && rm jigmo.zip)
fi
ls -la ckpt fonts
python -c "import torch; print('torch', torch.__version__, 'MPS available:', torch.backends.mps.is_available())"
