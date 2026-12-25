"""Masked sensor-attention baseline: a supervised adaptation of the HeteroWear encoder (arXiv:2611.19027, Sec. IV).

Kept from the original: per-sensor patch tokens, a two-layer four-head pre-norm temporal Transformer per sensor, mean pooling to
one vector per sensor, a sensor embedding, a four-layer four-head cross-sensor Transformer in which missing sensors are excluded
by a padding mask, and four latent queries with cross-attention, one self-attention block and mean pooling.
Not kept: self-supervised multi-dataset pretraining, the consistency and masked-modeling losses, and location/device/rate context.
Same usage as train.py; model name: sensorattn.
"""
import sys, train, lcmaf
from lcmaf import *

class Block(nn.Module):
    """Pre-norm attention block; mask is True for tokens that may be attended to."""
    def __init__(s, h, heads, p, cross=False):
        super().__init__(); s.k, s.p = heads, p
        s.n1, s.n2 = nn.LayerNorm(h), nn.LayerNorm(h); s.nk = nn.LayerNorm(h) if cross else None
        s.q, s.kv, s.o = nn.Linear(h,h), nn.Linear(h,2*h), nn.Linear(h,h); s.d = nn.Dropout(p)
        s.ff = nn.Sequential(nn.Linear(h,2*h), nn.GELU(), nn.Dropout(p), nn.Linear(2*h,h), nn.Dropout(p))
    def forward(s, x, ctx=None, mask=None):
        a = s.n1(x); c = a if ctx is None else s.nk(ctx); B,N,H = a.shape; f = lambda t: t.view(B,-1,s.k,H//s.k).transpose(1,2)
        k, v = s.kv(c).chunk(2,-1); w = f(s.q(a)) @ f(k).transpose(-2,-1) / (H//s.k)**.5
        if mask is not None: w = w.masked_fill(~mask[:,None,None,:], -1e4)
        w = F.dropout(w.softmax(-1), s.p, s.training)
        x = x + s.d(s.o((w @ f(v)).transpose(1,2).reshape(B,N,H))); return x + s.ff(s.n2(x))

class SensorAttention(nn.Module):
    def __init__(s, c, k, h=128, p=.25, patch=16, T=128):
        super().__init__(); s.M, s.patch = c//3, patch
        s.tok = nn.ModuleList([nn.Linear(3*patch,h) for _ in range(s.M)]); s.pos = nn.Parameter(torch.randn(1,T//patch,h)*.02)
        s.temp = nn.ModuleList([nn.ModuleList([Block(h,4,p) for _ in range(2)]) for _ in range(s.M)])
        s.emb = nn.Parameter(torch.randn(1,s.M,h)*.02); s.cross = nn.ModuleList([Block(h,4,p) for _ in range(4)])
        s.lat = nn.Parameter(torch.randn(1,4,h)*.02); s.ca, s.sa = Block(h,4,p,True), Block(h,4,p)
        s.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask):
        B = len(x); u = []
        for m in range(s.M):
            z = s.tok[m](x[:,:,3*m:3*m+3].reshape(B,-1,3*s.patch)) + s.pos
            for b in s.temp[m]: z = b(z)
            u.append(z.mean(1))
        u = torch.stack(u,1) + s.emb; ok = mask > .5
        for b in s.cross: u = b(u, mask=ok)
        return s.head(s.sa(s.ca(s.lat.expand(B,-1,-1), u, ok)).mean(1))

lcmaf.BASE['sensorattn'] = train.BASE['sensorattn'] = SensorAttention
if __name__ == '__main__': train.main(*sys.argv[1:7])
