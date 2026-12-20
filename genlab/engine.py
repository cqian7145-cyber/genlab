"""Training objectives and reproducible inference. No web or persistence code here."""
import math
import time

import torch
from torch.nn import functional as F

from .data import DIGITS, INSTRUCTIONS, TEXT, mnist, plane, segments
from .models import build


def schedule(n, name, device):
    u = torch.linspace(0, 1, n + 1, device=device)
    if name == "linear":
        # Resample the cumulative signal of the 1000-step linear beta schedule.
        ref = (1 - torch.linspace(.0001, .02, 1000, device=device)).cumprod(0)
        return torch.cat([u[:1] + 1, ref[(u[1:] * 1000).round().long() - 1]])
    a = ((u + .008) / 1.008 * math.pi / 2).cos().square()
    return torch.cat([u[:1] + 1, (a[1:] / a[:-1]).clamp(.001, 1).cumprod(0)])


def ode_step(net, x, t, h, solver):
    k = net(x, t)
    z = x + h * k
    if solver == "heun":
        return x + h * .5 * (k + net(z, t + h))
    return z


def rounded(x, scale=1000):
    return ((x.detach().cpu() * scale).round() / scale).tolist()


def images(x):
    return (x.detach().cpu().clamp(0, 1) * 255).round().byte().flatten(1).tolist()


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def sample_text(net, vocab, args, device, rng):
    prompt = args["prompt"] or "春"
    unknown = sorted(set(prompt) - set(vocab))
    ids = [vocab.index(ch) if ch in vocab else 0 for ch in prompt]
    tokens = []
    for i in range(args["length"]):
        x = torch.tensor([ids[-net.context:]], device=device)
        scores, attn = net(x, True)
        p, order = (scores[0, -1] / args["temperature"]).softmax(0).sort(descending=True)
        p[p.cumsum(0) - p >= args["topP"]] = 0
        p[args["topK"]:] = 0
        p = p / p.sum()
        if i == 0:
            first = [[vocab[int(j)], float(w)] for w, j in zip(p[:10], order[:10]) if w > 0]
            embedding = rounded(net.emb(x)[0, :, :8])
            attention = rounded(attn[0])
            context = [vocab[j] for j in ids[-net.context:]]
        idx = int(order[torch.multinomial(p, 1, generator=rng)].item())
        tokens.append(vocab[idx])
        ids.append(idx)
    return dict(type="text", prompt=prompt, tokens=tokens, first=first, attention=attention,
                context=context, embedding=embedding, unknown=unknown)


@torch.inference_mode()
def sample(net, c, device, args, vocab="", data=None):
    net.eval()
    rng = torch.Generator(device=device).manual_seed(args["seed"])
    kind, name = c["kind"], c["dataset"]
    rand = lambda *dims: torch.randn(*dims, device=device, generator=rng)
    steps = args["steps"]
    is_image = name in DIGITS
    if kind == "ar":
        return sample_text(net, vocab, args, device, rng)
    if kind == "mlp":
        x = torch.tensor([[0., 0], [0., 1], [1., 0], [1., 1]], device=device)
        layers = [rounded(x)]
        for layer in net:
            x = layer(x)
            if isinstance(layer, torch.nn.SiLU):
                layers.append(rounded(x))
        return dict(type="xor", layers=layers, predicted=rounded(x.sigmoid().flatten()))
    if kind == "vae":
        a, b = torch.tensor([args["a"], args["b"]], device=device, dtype=torch.float)
        z = torch.lerp(a, b, torch.linspace(0, 1, 9, device=device)[:, None])
        if data is None:
            data = mnist() if name == "mnist" else segments()
        x = data[:512].to(device).float() / 255
        mu = net.encoder(x)[:, :2]
        return dict(type="vae", latent=rounded(mu), source=images(x[:8]),
                    recon=images(net.decoder(mu[:8]).sigmoid()), strip=images(net.decoder(z).sigmoid()))
    if kind in ("realnvp", "gan"):
        x = rand(768, 2)
        if kind == "gan":
            return dict(type="points", frames=[rounded(net.generator(x))])
        trace = [(x, x.new_zeros(len(x)))]
        y, _ = net(x, trace=trace)
        z, _ = net(y, inverse=True)
        return dict(type="points", frames=[rounded(t) for t, _ in trace],
                    logdet=[float(ld.mean()) for _, ld in trace], inverse_error=float((z - x).abs().max()))

    x = rand(8, 1, 28, 28) if is_image else rand(640, 2)
    states, grids, times = [], [], []
    if not is_image:
        axis = torch.linspace(-3, 3, 17, device=device)
        grid = torch.cartesian_prod(axis, axis)
    if kind == "ddpm":
        ab = schedule(c["steps"], c["schedule"], device)
        steps = c["steps"]
    stride = max(1, math.ceil(steps / 32))
    sync(device)
    start = time.perf_counter()
    for i in range(steps + 1):
        if i % stride == 0 or i == steps:
            states.append(x)
            times.append(i / steps)
        if i == steps:
            break
        if kind == "ddpm":
            j = steps - i
            a, prev = ab[j], ab[j - 1]
            eps = net(x, x.new_full((len(x),), j / steps))
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            beta = 1 - a / prev
            mean = (prev.sqrt() * beta * x0 + (a / prev).sqrt() * (1 - prev) * x) / (1 - a)
            x = mean + (beta * (1 - prev) / (1 - a)).sqrt() * rand(*x.shape) if j > 1 else mean
        else:
            x = ode_step(net, x, x.new_full((len(x),), i / steps), 1 / steps, args["solver"])
    sync(device)
    ms = (time.perf_counter() - start) * 1000
    if not torch.isfinite(x).all():
        raise ValueError("采样数值发散，请降低学习率或增加采样步数。")
    if is_image:
        return dict(type="digits", frames=[images((s + 1) / 2) for s in states], times=times,
                    ms=ms, steps=steps)
    for t in times:
        grids.append(rounded(net(grid, grid.new_full((len(grid),), t))))
    return dict(type="points", frames=[rounded(s) for s in states], times=times,
                grids=grids, ms=ms, steps=steps, solver=args["solver"])


def train(c, device, progress, stop, save, base=None):
    torch.manual_seed(c["seed"])
    kind, dataset, n = c["kind"], c["dataset"], c["batch"]
    is_image = dataset in DIGITS
    data, vocab = None, ""
    if is_image:
        data = mnist() if dataset == "mnist" else segments()
    if kind == "ar":
        corpus = c["corpus"].strip() or TEXT
        vocab = base["vocab"] if base else "�" + "".join(sorted(set(corpus + INSTRUCTIONS) - {"�"}))
        if base:
            corpus = c["corpus"].strip() or INSTRUCTIONS
            if set(corpus) - set(vocab):
                raise ValueError("微调语料含基础模型词表外字符，请先用包含这些字符的语料预训练。")
        ids = torch.tensor([vocab.index(ch) for ch in corpus * 40], device=device)
    net = build(c, vocab).to(device)
    if base:
        net.load_state_dict(base["model"], strict=c["mode"] != "lora")
    if kind == "gan":
        opt = torch.optim.Adam(net.generator.parameters(), lr=c["lr"], betas=(.5, .999))
        other = torch.optim.Adam(net.critic.parameters(), lr=c["dlr"], betas=(.5, .999))
    else:
        opt = torch.optim.Adam((p for p in net.parameters() if p.requires_grad), lr=c["lr"])
    if kind == "ddpm":
        ab = schedule(c["steps"], c["schedule"], device)
    if kind == "mlp":
        xor = torch.tensor([[0., 0], [0., 1], [1., 0], [1., 1]], device=device)
        labels = torch.tensor([0., 1, 1, 0], device=device)
    total = c["updates"]
    rand = lambda *dims: torch.randn(*dims, device=device)
    for step in range(1, total + 1):
        stop()
        net.train()
        opt.zero_grad(set_to_none=True)
        extra = {}
        if is_image:
            x = data[torch.randint(len(data), (n,))].to(device).float() / 255
            if kind != "vae":
                x = x * 2 - 1
        elif kind in ("gan", "realnvp", "flow"):
            x = plane(dataset, n, device, c["drawing"])
        if kind == "flow":
            z = torch.randn_like(x)
            t = torch.rand(n, device=device)
            xt = torch.lerp(z, x, t.view(n, *([1] * (x.ndim - 1))))
            loss = F.mse_loss(net(xt, t), x - z)
        elif kind == "ddpm":
            j = torch.randint(1, len(ab), (n,), device=device)
            a = ab[j, None, None, None]
            noise = torch.randn_like(x)
            xt = a.sqrt() * x + (1 - a).sqrt() * noise
            loss = F.mse_loss(net(xt, j / c["steps"]), noise)
        elif kind == "vae":
            rec, kl = net(x)
            loss = rec + c["beta"] * kl
            extra = {"reconstruction": rec, "KL": kl}
        elif kind == "gan":
            other.zero_grad(set_to_none=True)
            fake = net.generator(rand(n, 2))
            d = F.softplus(-net.critic(x)).mean() + F.softplus(net.critic(fake.detach())).mean()
            d.backward()
            other.step()
            loss = F.softplus(-net.critic(fake)).mean()
            extra = {"discriminator": d}
        elif kind == "realnvp":
            z, ld = net(x, inverse=True)
            loss = (.5 * z.square().sum(1) + math.log(2 * math.pi) - ld).mean()
            extra = {"log_likelihood": -loss, "log_det_inverse": ld.mean()}
        elif kind == "ar":
            ix = torch.randint(len(ids) - net.context, (n,), device=device)
            seq = ids[ix[:, None] + torch.arange(net.context + 1, device=device)]
            loss = F.cross_entropy(net(seq[:, :-1]).transpose(1, 2), seq[:, 1:])
        elif kind == "mlp":
            loss = F.binary_cross_entropy_with_logits(net(xor).flatten(), labels)
        else:
            raise ValueError(kind)
        if not torch.isfinite(loss):
            raise ValueError("Loss 非有限值，请减小学习率后重试。")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        if step == 1 or step == total or step % max(1, math.ceil(total / 180)) == 0:
            metrics = {k: float(v.detach()) for k, v in dict(loss=loss, **extra).items()}
            preview = None
            if kind == "gan":
                with torch.no_grad():
                    preview = rounded(net.generator(rand(192, 2)))
            progress(step, metrics, preview)
    stop()
    save(dict(model=net.state_dict(), config=c, vocab=vocab, step=total,
              parameters=sum(p.numel() for p in net.parameters()),
              trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)))
    return sample(net, c, device, c, vocab, data)
