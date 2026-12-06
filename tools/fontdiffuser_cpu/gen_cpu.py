# Generate 96px TW-Kai glyphs on CPU with fine-tuned FontDiffuser (FD_STEP, default 14705), Jigmo content, seed 7 (same start noise as the Kaggle runs).
# usage: gen_cpu.py <list file "<block> <cp>" per line> <repo dir> <branch>
# Writes <repo>/results/fdgen<step>/<cp>.png (FD_SEEDS=a,b,c: results/fdvar<step>/<cp>/s<seed>.png per seed); every PUSH_EVERY glyphs commits and pushes to <branch>. Skips glyphs already present.
import os, sys, time, types, subprocess, torch
LIST, REPO, BRANCH = sys.argv[1], sys.argv[2], sys.argv[3]
W = os.environ.get('FDW', os.path.expanduser('~/fdwork')); PUSH_EVERY = 20; STEP = os.environ.get('FD_STEP', '14705')
sys.path.insert(0, f'{W}/FontDiffuser')
for m in ['kornia', 'kornia.augmentation']:
    if m not in sys.modules:
        try: __import__(m)
        except Exception: sys.modules[m] = types.ModuleType(m)
import torchvision.transforms as T
from PIL import Image
from src import FontDiffuserModelDPM, FontDiffuserDPMPipeline, build_unet, build_style_encoder, build_content_encoder, build_ddpm_scheduler
from configs.fontdiffuser import get_parser
torch.set_num_threads(int(os.environ.get('FD_THREADS', os.cpu_count() or 4)))
SEEDS = [int(x) for x in os.environ.get('FD_SEEDS', '7').split(',')]; VAR = 'FD_SEEDS' in os.environ
RES = f'results/fdvar{STEP}' if VAR else f'results/fdgen{STEP}'; OUT = f'{REPO}/{RES}'; os.makedirs(OUT, exist_ok=True)
items = [l.split()[1] for l in open(LIST).read().splitlines() if l.strip()]
args = get_parser().parse_args([]); args.style_image_size = (96, 96); args.content_image_size = (96, 96)
tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5], [0.5])])
style = tf(Image.open(f'{W}/gc/ft_style.png').convert('RGB'))[None]
ck = f'{W}/ckpt{STEP}'
import json; assert str(json.load(open(f'{ck}/state.json'))['step']) == STEP, 'wrong checkpoint'; print('checkpoint', STEP, flush=True)
unet = build_unet(args=args); unet.load_state_dict(torch.load(f'{ck}/unet.pth', map_location='cpu'))
se = build_style_encoder(args=args); se.load_state_dict(torch.load(f'{ck}/style_encoder.pth', map_location='cpu'))
ce = build_content_encoder(args=args); ce.load_state_dict(torch.load(f'{ck}/content_encoder.pth', map_location='cpu'))
pipe = FontDiffuserDPMPipeline(model=FontDiffuserModelDPM(unet=unet, style_encoder=se, content_encoder=ce).eval(), ddpm_train_scheduler=build_ddpm_scheduler(args),
                               model_type=args.model_type, guidance_type=args.guidance_type, guidance_scale=args.guidance_scale)
def push(n):
    subprocess.run(['git', '-C', REPO, 'add', RES], check=False)
    if subprocess.run(['git', '-C', REPO, 'diff', '--cached', '--quiet']).returncode == 0: return
    subprocess.run(['git', '-C', REPO, 'commit', '-q', '-m', f'{os.path.basename(RES)}: {n} glyphs from {os.path.basename(LIST)}'], check=False)
    for i in range(4):
        if subprocess.run(['git', '-C', REPO, 'push', '-q', '-u', 'origin', BRANCH]).returncode == 0: print('pushed', n, flush=True); return
        time.sleep(2 ** (i + 1))
    print('PUSH FAILED', flush=True)
done = new = 0
for cp in items:
    outs = [f'{OUT}/{cp}/s{sd}.png' for sd in SEEDS] if VAR else [f'{OUT}/{cp}.png']
    if all(os.path.exists(o) for o in outs): done += 1; continue
    t = time.time()
    for sd, o in zip(SEEDS, outs):
        if os.path.exists(o): continue
        torch.manual_seed(sd)
        with torch.no_grad():
            img = pipe.generate(content_images=tf(Image.open(f'{W}/gc/content/{cp}.png').convert('RGB'))[None], style_images=style, batch_size=1,
                                order=args.order, num_inference_step=20, content_encoder_downsample_size=args.content_encoder_downsample_size,
                                t_start=None, t_end=None, dm_size=(96, 96), algorithm_type='dpmsolver++', skip_type='time_uniform',
                                method='multistep', correcting_x0_fn=None)[0]
        os.makedirs(os.path.dirname(o), exist_ok=True); img.convert('L').save(o)
    done += 1; new += 1
    print(f'{done}/{len(items)} {cp} {time.time() - t:.0f}s', flush=True)
    if new % PUSH_EVERY == 0: push(done)
push(done); print('DONE', done, flush=True)
