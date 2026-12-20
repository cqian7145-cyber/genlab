"""Small self-contained datasets. Only explicit MNIST runs touch the network."""
import gzip
import hashlib
import math
import os
from pathlib import Path
import struct
import urllib.request

import torch

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("GENLAB_HOME", ROOT / ".genlab")).resolve()
DATA = HOME / "datasets"
WEIGHTS = HOME / "checkpoints"
DIGITS = ("mnist", "segments")
PLANE = ("moons", "spiral", "checker", "gaussian", "ring", "draw")
TEXT = """春风吹过西湖，湖面上浮起一层薄雾。小船穿过石桥，岸边的柳树轻轻摇动。
机器人走到桌前，拿起红色的方块。机器人看见蓝色的球，把球放在桌上。
生成模型从数据中学习分布，从噪声中生成样本。神经网络通过梯度下降更新参数。
杭州的春天，西湖边的柳树在微风中摇动。西湖的夜晚，月亮倒映在水中。
The robot picks up the red cube. The robot moves the blue cube. The robot looks at the sky.
Artificial intelligence is a tool for learning. A model learns from data. A model generates text.
"""
INSTRUCTIONS = """问：什么是生成模型？答：从数据中学习分布并生成新样本的模型。
问：什么是梯度？答：损失函数对参数的偏导数组成的向量。
问：什么是扩散？答：先加噪，再学习逐步去噪。
问：什么是注意力？答：根据相关性对信息加权求和。
"""


def plane(name, n, device, drawing=()):
    u, v = torch.rand(2, n, device=device)
    if name == "moons":
        a = math.pi * u
        b = (v > .5).float()
        x = (1 - 2*b) * (a.cos() - .5)
        y = (1 - 2*b) * (a.sin() - .25)
        points = torch.stack([x, y], 1) * 1.42
    elif name == "spiral":
        a = (u.sqrt() * 3.5 + .35) * math.pi
        points = torch.stack([a.cos(), a.sin()], 1) * a[:, None] * .19
    elif name == "checker":
        x = u * 4 - 2
        y = v * 2 - 1
        y = y + y.floor() + (x.floor() % 2)
        return torch.stack([x, y], 1)
    elif name == "ring":
        a = (8 * u).floor() * math.pi / 4
        points = torch.stack([a.cos(), a.sin()], 1) * 1.85
        return points + .16 * torch.randn_like(points)
    elif name == "draw":
        pts = torch.as_tensor(drawing, device=device, dtype=torch.float)
        points = pts[torch.randint(len(pts), (n,), device=device)]
    else:
        return torch.randn(n, 2, device=device)
    return points + .065 * torch.randn_like(points)


def mnist():
    name = "train-images-idx3-ubyte.gz"
    path = DATA / name
    DATA.mkdir(parents=True, exist_ok=True)

    def valid(p):
        return p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == "f68b3c2dcbeaaa9fbdd348bbdeb94873"

    if not valid(path):
        tmp = path.with_suffix(".part")
        for host in ("https://storage.googleapis.com/cvdf-datasets/mnist/",
                     "https://ossci-datasets.s3.amazonaws.com/mnist/"):
            try:
                with urllib.request.urlopen(host + name, timeout=20) as stream:
                    tmp.write_bytes(stream.read(10_000_000))
                if valid(tmp):
                    tmp.replace(path)
                    break
            except OSError:
                continue
        else:
            raise RuntimeError(f"MNIST 下载或校验失败。请将官方 {name} 放到 {DATA}，或选择离线七段数字。")
    with gzip.open(path) as f:
        assert struct.unpack(">IIII", f.read(16)) == (2051, 60000, 28, 28)
        return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8).reshape(-1, 1, 28, 28)


def segments():
    masks = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"]
    bars = [(3, 6, 7, 21), (5, 14, 19, 22), (14, 23, 19, 22), (22, 25, 7, 21),
            (14, 23, 6, 9), (5, 14, 6, 9), (12, 16, 7, 21)]
    out = torch.zeros(10, 1, 28, 28, dtype=torch.uint8)
    for i, mask in enumerate(masks):
        for key, (a, b, c, d) in zip("abcdefg", bars):
            if key in mask:
                out[i, :, a:b, c:d] = 255
    return torch.cat([out.roll((i, j), (2, 3)) for i in range(-2, 3) for j in range(-2, 3)])
