# FontDiffuser CPU generation (TW-Kai, checkpoint 14705)

Generates the remaining 2,124 missing TW-Kai glyphs as 96 px PNGs on CPU, split into five lists
(`list_1.txt` … `list_5.txt`, ~425 glyphs each, `<block> <codepoint>` per line).

1. `bash setup_cpu.sh` – clones FontDiffuser (commit 7b28ce9c), builds a Python 3.10 venv with uv,
   downloads both checkpoints, 8316 (`qtng75/fd-twkai-ft-s2b`) and 14705 (`qtng75/fd-twkai-ft-s3`),
   into `~/fdwork/ckpt8316` and `~/fdwork/ckpt14705`, and the Jigmo content
   images (Kaggle dataset `qtng75/fd-twkai-gen-content`) into `~/fdwork`. Prints `SETUP_OK`.
2. `git checkout -B <branch>` in the repo, then start exactly one generator:
   `nohup flock -n /tmp/fdgen.lock ~/fdwork/venv/bin/python tools/fontdiffuser_cpu/gen_cpu.py tools/fontdiffuser_cpu/list_N.txt "$PWD" <branch> > ~/fdwork/gen.log 2>&1 &`
   It uses checkpoint 14705 (`FD_STEP` overrides) and writes `results/fdgen14705/<cp>.png`, commits and pushes every 20 glyphs, skips existing ones,
   so it can simply be restarted after a container restart. Ends with `DONE`.

Seed 7 for every glyph, same start noise as the Kaggle runs. ESRGAN upscaling is done later on Kaggle.

## Variants for faulty glyphs

`FD_SEEDS=101,102,103` makes `gen_cpu.py` generate one image per seed and write `results/fdvar14705/<cp>/s<seed>.png`
(same start noise per seed as the Kaggle kernel `gen3`). `list_var.txt` holds the 395 faulty glyphs (`ai/khaiphong/bads_all.json`), in reverse order.
