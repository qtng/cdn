"""Staged fine-tuning of FontDiffuser on TW-Kai on Apple Silicon (MPS).
Same recipe as the Kaggle kernel: content = Jigmo, target = TW-Kai, style = another TW-Kai glyph, phase-1 losses.
  python ft_mac.py --bench                 measure speed (fp32 and bf16, 60 steps each) + 10 sample glyphs, saves nothing
  python ft_mac.py --stop-at 10:00         train until 10:00 (next occurrence), checkpoint every 30 min, then previews
  python ft_mac.py --minutes 20            train for 20 minutes
Resumes automatically from ckpt_ft/ (or from Kaggle stage output copied there)."""
import os, sys, time, random, json, types, argparse, datetime
H = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '0.5')   # GPU may use at most ~50% of RAM; errors instead of freezing the Mac
ap = argparse.ArgumentParser()
ap.add_argument('--bench', action='store_true'); ap.add_argument('--stop-at'); ap.add_argument('--minutes', type=float)
ap.add_argument('--amp', default='bf16', choices=['none', 'bf16']); ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--accum', type=int, default=4, help='gradient accumulation: effective batch = batch * accum')
ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--ckpt-every', type=float, default=30)
ap.add_argument('--workers', type=int, default=2); ap.add_argument('--preview-n', type=int, default=0, help='limit previews (testing)')
A = ap.parse_args()
WARMUP, DROP_PROB, OFFSET_COEF, SEED = 500, 0.1, 0.5, 123

import importlib.machinery
def stub(name, **attrs):   # kornia / info_nce are only needed for SCR training; stub them if not installed
    m = types.ModuleType(name); m.__spec__ = importlib.machinery.ModuleSpec(name, None); m.__dict__.update(attrs)
    sys.modules[name] = m; return m
try: import kornia.augmentation  # noqa
except ImportError:
    stub('kornia', augmentation=stub('kornia.augmentation'))
try: import info_nce  # noqa
except ImportError:
    stub('info_nce', InfoNCE=object)
sys.path.insert(0, H + '/FontDiffuser'); sys.path.insert(0, H)
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import deform_torch; deform_torch.patch()          # deformable conv on the GPU instead of CPU fallback
from src import (FontDiffuserModel, FontDiffuserModelDPM, FontDiffuserDPMPipeline,
                 build_unet, build_style_encoder, build_content_encoder, build_ddpm_scheduler)
from configs.fontdiffuser import get_parser

dev = os.environ.get('FD_DEV', 'mps')   # FD_DEV=cpu only for a dry run of the code
if dev == 'mps': assert torch.backends.mps.is_available(), 'MPS (Apple GPU) not available: aborting instead of running on CPU'
def sync():
    if dev == 'mps': torch.mps.synchronize()
DD = H + '/data'
tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5], [0.5])])

class DS(torch.utils.data.Dataset):
    def __init__(s, train): s.train = train
    def __len__(s): return 10 ** 9
    def __getitem__(s, i):
        c = random.choice(s.train); st = random.choice(s.train)
        while st == c: st = random.choice(s.train)
        L = lambda p: tf(Image.open(p).convert('RGB'))
        return L(f'{DD}/content/{c}.png'), L(f'{DD}/target/{st}.png'), L(f'{DD}/target/{c}.png')
def winit(w): random.seed(SEED * 1000 + w + int(time.time()))

def deadline():
    if A.minutes: return time.time() + A.minutes * 60
    if A.stop_at:
        hh, mm = map(int, A.stop_at.split(':')); now = datetime.datetime.now()
        t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if t <= now: t += datetime.timedelta(days=1)
        return t.timestamp()
    return None

def main():
    T0 = time.time()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    args = get_parser().parse_args([]); args.style_image_size = (96, 96); args.content_image_size = (96, 96)
    allc = open(f'{DD}/all.txt').read().split(); val = set(open(H + '/val.txt').read().split())
    train = [c for c in allc if c not in val]
    print('torch', torch.__version__, '| train chars', len(train), 'val', len(val), flush=True)
    dl = iter(torch.utils.data.DataLoader(DS(train), batch_size=A.batch, num_workers=A.workers,
                                          worker_init_fn=winit, persistent_workers=A.workers > 0))
    unet = build_unet(args=args); se = build_style_encoder(args=args); ce = build_content_encoder(args=args)
    CK = H + '/ckpt_ft'
    if os.path.exists(f'{CK}/state.json') and not A.bench:
        step0 = json.load(open(f'{CK}/state.json'))['step']; src = CK
    else:
        step0, src = 0, H + '/ckpt'
    print('weights from', src, 'step', step0, flush=True)
    unet.load_state_dict(torch.load(f'{src}/unet.pth', map_location='cpu'))
    se.load_state_dict(torch.load(f'{src}/style_encoder.pth', map_location='cpu'))
    ce.load_state_dict(torch.load(f'{src}/content_encoder.pth', map_location='cpu'))
    model = FontDiffuserModel(unet=unet, style_encoder=se, content_encoder=ce).to(dev)
    sched = build_ddpm_scheduler(args)
    opt = torch.optim.AdamW(model.parameters(), lr=A.lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    if step0 and os.path.exists(f'{src}/opt.pth'):
        opt.load_state_dict(torch.load(f'{src}/opt.pth', map_location='cpu')['opt'])

    def save(step):
        os.makedirs(CK, exist_ok=True)
        for n, m in (('unet', model.unet), ('style_encoder', model.style_encoder), ('content_encoder', model.content_encoder)):
            torch.save(m.state_dict(), f'{CK}/{n}.tmp'); os.replace(f'{CK}/{n}.tmp', f'{CK}/{n}.pth')
        torch.save({'opt': opt.state_dict()}, f'{CK}/opt.tmp'); os.replace(f'{CK}/opt.tmp', f'{CK}/opt.pth')
        json.dump({'step': step, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, open(f'{CK}/state.json', 'w'))
        print(f'saved step {step}', flush=True)

    def preview(PV, items):
        model.eval()
        dpm = FontDiffuserModelDPM(unet=model.unet, style_encoder=model.style_encoder, content_encoder=model.content_encoder)
        pipe = FontDiffuserDPMPipeline(model=dpm, ddpm_train_scheduler=sched, model_type=args.model_type,
                                       guidance_type=args.guidance_type, guidance_scale=args.guidance_scale)
        style = tf(Image.open(H + '/ft_style.png').convert('RGB'))[None].to(dev)
        if PV: os.makedirs(PV, exist_ok=True)
        t = time.time()
        for c, p in items:
            torch.manual_seed(7)
            with torch.no_grad():
                img = pipe.generate(content_images=tf(Image.open(p).convert('RGB'))[None].to(dev), style_images=style, batch_size=1,
                                    order=args.order, num_inference_step=20, content_encoder_downsample_size=args.content_encoder_downsample_size,
                                    t_start=None, t_end=None, dm_size=(96, 96), algorithm_type='dpmsolver++', skip_type='time_uniform',
                                    method='multistep', correcting_x0_fn=None)[0]
            if PV: img.save(f'{PV}/{c}.png')
        dt = (time.time() - t) / max(1, len(items))
        print(f'preview {PV or "(bench)"}: {len(items)} glyphs, {dt:.2f} s/glyph', flush=True)
        return dt
    items = [(c, f'{DD}/content/{c}.png') for c in sorted(val)] + \
            [(c, f'{DD}/test_content/{c}.png') for c in open(H + '/test.txt').read().split()]
    if A.preview_n: items = items[:A.preview_n]

    def train_steps(step, n_or_deadline, amp, bench=False):
        losses = []; t0 = time.time(); last_ck = time.time(); n = 0; micro = [0]; opt.zero_grad(set_to_none=True)
        while (n < n_or_deadline) if bench else (n_or_deadline is None or time.time() < n_or_deadline):
            model.train()
            content, style, target = [x.to(dev) for x in next(dl)]
            bsz = target.shape[0]
            noise = torch.randn_like(target)
            t = torch.randint(0, sched.config.num_train_timesteps, (bsz,)).long()
            x_t = sched.add_noise(target.cpu(), noise.cpu(), t).to(dev); t = t.to(dev)
            m = torch.bernoulli(torch.full((bsz,), DROP_PROB)).bool().to(dev)
            content[m] = 1; style[m] = 1
            lr = A.lr * min(1.0, (step + 1) / WARMUP)
            for g in opt.param_groups: g['lr'] = lr
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                pred, off = model(x_t=x_t, timesteps=t, style_images=style, content_images=content,
                                  content_encoder_downsample_size=args.content_encoder_downsample_size)
            loss = F.mse_loss(pred.float(), noise.float()) + OFFSET_COEF * off.float() / 2
            (loss / A.accum).backward(); micro[0] += 1; losses.append(loss.item())
            if micro[0] % A.accum: continue          # accumulate A.accum micro-batches = one optimizer step
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            step += 1; n += 1
            if bench and n % 5 == 0: print(f'  bench step {n}', flush=True)
            if n == 10 and bench: sync(); t0 = time.time()   # skip warm-up steps in timing
            if not bench and step % 100 == 0:
                print(f'{time.strftime("%H:%M:%S")} step {step} loss {np.mean(losses[-100:]):.4f} lr {lr:.2e} '
                      f'{n / (time.time() - t0):.2f} it/s', flush=True)
            if not bench and time.time() - last_ck > A.ckpt_every * 60: save(step); last_ck = time.time()
        sync()
        rate = (n - (10 if bench else 0)) / (time.time() - t0)
        return step, rate, losses

    if A.bench:
        res = {}
        for name, amp in (('fp32', False), ('bf16', True)):
            try:
                torch.mps.empty_cache(); _, rate, l = train_steps(0, 30, amp, bench=True)
                res[name] = rate; print(f'BENCH train {name}: {rate:.3f} steps/s (effective batch {A.batch * A.accum}), loss {np.mean(l[-20:]):.4f}, '
                      f'GPU mem {torch.mps.driver_allocated_memory() / 1e9:.1f} GB', flush=True)
            except Exception as e:
                print(f'BENCH train {name} failed: {str(e)[:300]}', flush=True)
        torch.mps.empty_cache(); res['gen_s_per_glyph'] = preview(None, items[:10])
        res['mem_GB'] = torch.mps.driver_allocated_memory() / 1e9 if dev == 'mps' else None
        print('BENCH', json.dumps(res), flush=True)
        return

    end = deadline()
    if step0 == 0 and not os.path.exists(H + '/preview_pretrained'): preview(H + '/preview_pretrained', items)
    print('setup', round(time.time() - T0), 's; training until',
          datetime.datetime.fromtimestamp(end).strftime('%Y-%m-%d %H:%M') if end else 'stopped', flush=True)
    # leave ~3 min at the end for saving and previews
    step, rate, losses = train_steps(step0, None if end is None else end - 180, A.amp == 'bf16')
    save(step)
    preview(H + f'/preview_step{step}', items)
    json.dump({'step': step, 'steps_this_run': step - step0, 'it_s': rate,
               'loss_last100': float(np.mean(losses[-100:])) if losses else None},
              open(H + '/last_run.json', 'w'))
    print('run done', open(H + '/last_run.json').read(), flush=True)

if __name__ == '__main__':
    main()
