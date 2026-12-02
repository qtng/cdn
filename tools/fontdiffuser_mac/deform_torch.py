"""Pure-PyTorch replacement for torchvision's deform_conv2d (no mask, groups=1),
built on grid_sample so it runs natively on Apple MPS instead of falling back to the CPU."""
import torch, torch.nn.functional as F
import torchvision

def deform_conv2d_torch(x, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
    assert mask is None
    B, C, H, W = x.shape
    Cout, Cin, kh, kw = weight.shape
    assert Cin == C, 'groups != 1 not supported'
    sh, sw = stride; ph, pw = padding; dh, dw = dilation
    Ho, Wo = offset.shape[-2:]
    K = kh * kw
    og = offset.shape[1] // (2 * K)
    dev, dt = x.device, x.dtype
    ky, kx = torch.meshgrid(torch.arange(kh, device=dev), torch.arange(kw, device=dev), indexing='ij')
    oy, ox = torch.meshgrid(torch.arange(Ho, device=dev), torch.arange(Wo, device=dev), indexing='ij')
    by = (oy * sh - ph)[None] + (ky.reshape(K) * dh)[:, None, None]          # K,Ho,Wo
    bx = (ox * sw - pw)[None] + (kx.reshape(K) * dw)[:, None, None]
    off = offset.view(B, og, K, 2, Ho, Wo)
    py = by.to(dt) + off[:, :, :, 0]                                       # B,og,K,Ho,Wo
    px = bx.to(dt) + off[:, :, :, 1]
    gx = 2 * px / max(W - 1, 1) - 1; gy = 2 * py / max(H - 1, 1) - 1
    grid = torch.stack((gx, gy), -1).view(B * og, K * Ho, Wo, 2)
    xs = x.view(B * og, C // og, H, W)
    s = F.grid_sample(xs, grid, mode='bilinear', padding_mode='zeros', align_corners=True)  # B*og, C/og, K*Ho, Wo
    cols = s.view(B, C, K, Ho * Wo).reshape(B, C * K, Ho * Wo)
    out = torch.einsum('ok,bkl->bol', weight.reshape(Cout, C * K), cols).view(B, Cout, Ho, Wo)
    if bias is not None: out = out + bias[None, :, None, None]
    return out

def patch():
    """Route torchvision.ops.DeformConv2d through the pure-PyTorch version."""
    from torchvision.ops import DeformConv2d
    def forward(self, input, offset, mask=None):
        return deform_conv2d_torch(input, offset, self.weight, self.bias, stride=self.stride,
                                   padding=self.padding, dilation=self.dilation, mask=mask)
    DeformConv2d.forward = forward

if __name__ == '__main__':  # numerical check against torchvision (CPU)
    from torchvision.ops import deform_conv2d
    torch.manual_seed(0)
    for (B, C, H, W) in [(2, 8, 12, 12), (1, 16, 24, 24)]:
        x = torch.randn(B, C, H, W, dtype=torch.float64, requires_grad=True)
        off = (torch.randn(B, 18, H, W, dtype=torch.float64) * 3).requires_grad_()
        w = torch.randn(C, C, 3, 3, dtype=torch.float64, requires_grad=True); b = torch.randn(C, dtype=torch.float64, requires_grad=True)
        r = deform_conv2d(x, off, w, b, padding=(1, 1)); m = deform_conv2d_torch(x, off, w, b, padding=(1, 1))
        g1 = torch.autograd.grad(r.sum(), (x, off, w, b)); g2 = torch.autograd.grad(m.sum(), (x, off, w, b))
        print('fwd', (r - m).abs().max().item(), 'grad', [round((a - c).abs().max().item(), 9) for a, c in zip(g1, g2)])
