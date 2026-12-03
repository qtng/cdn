# FontDiffuser CPU generation (TW-Kai, checkpoint 8316)

Generates the remaining missing TW-Kai glyphs as 96 px PNGs on CPU, split into three lists
(`list_a.txt`, `list_b.txt`, `list_c.txt`, 708 glyphs each, `<block> <codepoint>` per line).

1. `bash setup_cpu.sh` – clones FontDiffuser (commit 7b28ce9c), builds a Python 3.10 venv with uv,
   downloads checkpoint 8316 (Kaggle kernel output `qtng75/fd-twkai-ft-s2b`) and the Jigmo content
   images (Kaggle dataset `qtng75/fd-twkai-gen-content`) into `~/fdwork`. Prints `SETUP_OK`.
2. `git checkout -B <branch>` in the repo, then start exactly one generator:
   `nohup flock -n /tmp/fdgen.lock ~/fdwork/venv/bin/python tools/fontdiffuser_cpu/gen_cpu.py tools/fontdiffuser_cpu/list_X.txt "$PWD" <branch> > ~/fdwork/gen.log 2>&1 &`
   It writes `results/fdgen/<cp>.png`, commits and pushes every 20 glyphs, skips existing ones,
   so it can simply be restarted after a container restart. Ends with `DONE`.

Seed 7 for every glyph, same start noise as the Kaggle runs. ESRGAN upscaling is done later on Kaggle.
