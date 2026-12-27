"""Byte embeddings, gated recurrent block and attention baseline."""
import torch as t, torch.nn as n, torch.nn.functional as f
d = 256
L = lambda a=d, b=d: n.Linear(a, b, bias=False)
N = lambda: n.RMSNorm(d, eps=1e-05)

def split(x):
    return x.unflatten(-1, (4, 64)).transpose(1, 2)

def merge(x):
    return x.transpose(1, 2).flatten(2)

def attention(q, k, v):
    return merge(f.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True))

class Block(n.Module):

    def __init__(self, m, w):
        super().__init__()
        self.m = m
        self.norm = N()
        self.post = N()
        self.ff = n.Sequential(L(d, w), n.GELU(), L(w, d))
        self.k = L()
        self.v = L()
        self.q = L(2 * d if m == 'E' else d)
        self.o = L()
        if m == 'D':
            self.ab = L(d, 8)
            self.g = L()
            self.h = n.RMSNorm(64, eps=1e-05, elementwise_affine=False)
            self.w = n.Parameter(t.full((d, 1, 4), 0.25))
        if m == 'E':
            self.gu = L(2 * d, 2 * d)

    def forward(self, x):
        a = self.norm(x)
        k, v = (self.k(a), self.v(a))
        if self.m == 'D':

            def conv(y):
                return split(f.conv1d(f.pad(y.transpose(1, 2), (3, 0)), self.w, groups=d).transpose(1, 2))
            q, k, v = (conv(self.q(a)), conv(k), conv(v))
            q, k = [y / (y.square().sum(-1, True) + 1e-06).sqrt() for y in (q, k)]
            al, be = self.ab(a).sigmoid().transpose(1, 2).chunk(2, 1)
            log = al.clamp_min(1e-08).log().cumsum(-1)
            dec = (log.unsqueeze(-1) - log.unsqueeze(-2)).tril().exp().tril()
            mat = (k @ k.transpose(-1, -2) * dec * be.unsqueeze(-1)).tril(-1)
            u = t.linalg.solve_triangular(mat, be.unsqueeze(-1) * v, upper=False, unitriangular=True)
            x = x + self.o(merge(self.h(q @ k.transpose(-1, -2) * dec @ u)) * f.silu(self.g(a)))
        elif self.m == 'A':
            x = x + self.o(attention(self.q(a), k, v))
        else:
            addr = x
            state = t.zeros_like(x)
            for _ in range(2):
                addr = attention(self.q(t.cat([addr, state], -1)), k, v)
                g, u = self.gu(t.cat([state, addr], -1)).chunk(2, -1)
                state = t.lerp(u, state, g.sigmoid())
            x = x + addr + state
        a = self.post(x)
        x = x + self.ff(a)
        return self.o(x) if self.m == 'E' else x

class Model(n.Module):

    def __init__(self, name):
        super().__init__()
        self.emb = n.Embedding(256, d)
        n.init.normal_(self.emb.weight, std=0.04)
        self.net = n.Sequential(*[Block(m, w) for m, w in name], N())

    def forward(self, x):
        p = t.arange(x.size(1), device=x.device)[:, None] * 10000 ** (-t.arange(0, d, 2, device=x.device) / d)
        return self.net(self.emb(x) + 0.015 * t.cat([p.sin(), p.cos()], 1)) @ self.emb.weight.T
configs = {'H': [('D', 256), ('A', 896)], 'E': [('E', 1159)], 'EH': [('D', 256), ('E', 256)]}
configs['EH+R'] = configs['EH']

class Extra(Block):

    def __init__(self, mode):
        super().__init__('E', 224 if mode == 'EH2' else 128)
        self.mode = mode
        if mode == 'EH2':
            self.down = L(d, 32)
            self.up = L(32, d)
        else:
            self.mix = L()

    def forward(self, x):
        a = self.norm(x)
        k, v = (self.k(a), self.v(a))
        addr = x
        state = t.zeros_like(x)
        for i in range(2):
            addr = attention(self.q(t.cat([addr, state], -1)), k, v)
            if self.mode == 'EH3':
                addr = t.lerp(addr, a, self.mix(state + addr).sigmoid())
            g, u = self.gu(t.cat([state, addr], -1)).chunk(2, -1)
            if self.mode == 'EH2':
                u = state + self.up(self.down(u - state).tanh())
            state = t.lerp(u, state, g.sigmoid())
        x = x + addr + state
        return self.o(x + self.ff(self.post(x)))
spec = {'EH2': [('D', 256), ('E', 256)], 'EH3': [('D', 256), ('E', 256)], 'H': configs['H'], 'E': configs['E'], 'EH1': configs['EH'], 'Transformer': [('A', 643), ('A', 643)]}

def build(tag):
    m = Model(spec[tag])
    if tag in ('EH2', 'EH3'):
        m.net[1] = Extra(tag)
    return m
