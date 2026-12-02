# FontDiffuser fine-tuning on Apple Silicon (TW-Kai)

Fine-tunes FontDiffuser (96 px) so it learns TW-Kai style incl. traditional components
(content = Jigmo glyph, target = TW-Kai glyph). Runs on the Mac GPU (MPS).

```bash
./setup.sh                      # venv + FontDiffuser code + pretrained weights + TW-Kai + Jigmo (~1.5 GB, public sources)
. env/bin/activate
python prep_data.py             # renders ~77,600 training pairs into data/
python ft_mac.py --bench        # speed test (saves nothing): BENCH lines
nohup python ft_mac.py --stop-at 10:00 > train.log 2>&1 &   # train until 10:00, checkpoints every 30 min
```

- Checkpoints: `ckpt_ft/` (resumed automatically). Previews: `preview_pretrained/`, `preview_step<N>/`
  (53 validation chars with traditional components from `val.txt`, 20 test chars from `test.txt`).
- `deform_torch.py`: pure-PyTorch deformable convolution (grid_sample) so it runs on MPS instead of CPU fallback;
  verified against torchvision to ~1e-14.
- Aborts if MPS is unavailable instead of silently training on CPU.
