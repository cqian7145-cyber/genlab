"""Small PyTorch models for the interactive workbench."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(d, out, width=96):
    return nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out))


def clock(t):
    phase = t.reshape(-1, 1) * (torch.arange(1, 9, device=t.device) * torch.pi)
    return torch.cat((phase.sin(), phase.cos()), 1)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(18, 2, 128)

    def forward(self, x, t):
        return self.net(torch.cat([x, clock(t)], 1))


class GAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = mlp(2, 2)
        self.critic = mlp(2, 1)


class RealNVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(mlp(1, 2, 48) for _ in range(6))

    def forward(self, x, inverse=False, trace=None):
        ld = x.new_zeros(len(x))
        order = range(len(self.layers))
        for i in (reversed(order) if inverse else order):
            a, b = (x.flip(1) if i % 2 else x).chunk(2, 1)
            s, shift = self.layers[i](a).chunk(2, 1)
            s = .85 * s.tanh()
            if inverse:
                b = (b - shift) * (-s).exp()
                ld -= s[:, 0]
            else:
                b = b * s.exp() + shift
                ld += s[:, 0]
            x = torch.cat([b, a] if i % 2 else [a, b], 1)
            if trace is not None:
                trace.append((x, ld.clone()))
        return x, ld


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.SiLU(),
                                     nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 4))
        self.decoder = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 256),
                                     nn.SiLU(), nn.Linear(256, 784), nn.Unflatten(1, (1, 28, 28)))

    def forward(self, x):
        mu, logvar = self.encoder(x).chunk(2, 1)
        logvar = logvar.clamp(-10, 10)
        z = mu + (.5 * logvar).exp() * torch.randn_like(mu)
        logits = self.decoder(z)
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
        kl = .5 * (mu.square() + logvar.exp() - logvar - 1).sum(1).mean()
        return rec, kl


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.first, self.second = block(1, 16), block(16, 32)
        self.bottom = block(32, 64)
        self.up1, self.up2 = block(96, 32), block(48, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x, t):
        a = self.first(x)
        b = self.second(F.avg_pool2d(a, 2))
        h = self.bottom(F.avg_pool2d(b, 2)) + self.time(clock(t))[:, :, None, None]
        h = self.up1(torch.cat([F.interpolate(h, scale_factor=2), b], 1))
        h = self.up2(torch.cat([F.interpolate(h, scale_factor=2), a], 1))
        return self.out(h)


class CharGPT(nn.Module):
    context = 32

    def __init__(self, vocab, rank=0, alpha=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, 64)
        self.pos = nn.Parameter(torch.randn(self.context, 64) * .02)
        self.norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, vocab))
        self.rank = rank
        if rank:
            self.requires_grad_(False)
            self.adapter = nn.Sequential(nn.Linear(64, rank, bias=False), nn.Linear(rank, vocab, bias=False))
            nn.init.zeros_(self.adapter[1].weight)
            self.scale = alpha / rank

    def forward(self, ids, inspect=False):
        n = ids.shape[1]
        x = self.emb(ids) + self.pos[:n]
        q = self.norm(x)
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        a, weights = self.attention(q, q, q, attn_mask=mask, need_weights=inspect, average_attn_weights=False)
        x = x + a
        x = x + self.ff(x)
        y = self.head(x)
        if self.rank:
            y = y + self.adapter(x) * self.scale
        return (y, weights) if inspect else y


def build(c, vocab=""):
    kind = c["kind"]
    if kind == "ar":
        return CharGPT(len(vocab), c["rank"] if c["mode"] == "lora" else 0, c["alpha"])
    if kind == "flow" and c["dataset"] in ("mnist", "segments"):
        return TinyUNet()
    constructors = {"flow": Velocity, "ddpm": TinyUNet, "gan": GAN, "vae": VAE,
                    "realnvp": RealNVP, "mlp": lambda: mlp(2, 1, 8)}
    return constructors[kind]()
