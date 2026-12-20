"""Local API for GenLab. Start a single Uvicorn worker bound to loopback."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import math
import os
from threading import Lock
import time
from typing import Literal
from urllib.parse import urlsplit

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import store
from .data import ROOT, WEIGHTS, DIGITS, PLANE
from .engine import sample, train
from .models import build

compute = Lock()
DATASETS = dict(vae=DIGITS, ddpm=DIGITS, flow=PLANE + DIGITS, gan=PLANE,
                realnvp=PLANE, ar=("text",), mlp=("xor",))


class Sampling(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seed: int = Field(42, ge=0, le=2147483647)
    steps: int = Field(32, ge=2, le=256)
    solver: Literal["heun", "euler"] = "heun"
    prompt: str = Field("春风", max_length=200)
    length: int = Field(48, ge=1, le=200)
    temperature: float = Field(.8, ge=.05, le=3)
    topP: float = Field(.95, gt=0, le=1)
    topK: int = Field(12, ge=1, le=200)
    a: tuple[float, float] = (-1., -1.)
    b: tuple[float, float] = (1., 1.)


class Config(Sampling):
    kind: Literal["flow", "vae", "ddpm", "realnvp", "gan", "ar", "mlp"] = "flow"
    dataset: str = "moons"
    updates: int = Field(1000, ge=1, le=100000)
    batch: int = Field(128, ge=1, le=512)
    lr: float = Field(.001, ge=.000001, le=.1)
    dlr: float = Field(.0002, ge=.000001, le=.1)
    beta: float = Field(1., ge=0, le=10)
    schedule: Literal["linear", "cosine"] = "cosine"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    drawing: list[tuple[float, float]] = Field(default_factory=list, max_length=1500)
    corpus: str = Field("", max_length=5000)
    mode: Literal["pretrain", "sft", "lora"] = "pretrain"
    base: str = Field("", pattern="^([a-f0-9]{12})?$")
    rank: int = Field(4, ge=1, le=32)
    alpha: int = Field(8, ge=1, le=64)

    @model_validator(mode="after")
    def compatible(self):
        if self.dataset not in DATASETS[self.kind]:
            raise ValueError("模型和数据集不匹配")
        if self.dataset == "draw" and len(self.drawing) < 8:
            raise ValueError("请先在画布上绘制至少 8 个点")
        if any(abs(v) > 6 for pt in self.drawing for v in pt):
            raise ValueError("绘图坐标超出范围")
        if self.mode != "pretrain" and (not self.base or self.kind != "ar"):
            raise ValueError("请选择已预训练的字符模型")
        if self.kind == "ar" and self.batch * len(set(self.corpus)) > 100000:
            raise ValueError("请减少语料字符种类或批量大小")
        return self


def system():
    gpu = torch.cuda.is_available()
    return dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0) if gpu else None,
                free_mb=int(torch.cuda.mem_get_info()[0] / 2**20) if gpu else None,
                cpu=os.cpu_count(), busy=compute.locked())


def read_run(rid, result=False):
    try:
        return store.get(rid, result)
    except KeyError:
        raise HTTPException(404, "找不到该实验") from None


def checkpoint(rid):
    item = read_run(rid)
    path = WEIGHTS / (rid + ".pt")
    if not item.get("checkpoint") or not path.is_file():
        raise HTTPException(409, "模型权重尚不可用")
    return path


class Cancelled(Exception):
    pass


def run_job(rid, config):
    with compute:
        started = time.monotonic()

        def check():
            while True:
                status = store.get(rid)["status"]
                if status == "cancelled":
                    raise Cancelled
                if status != "paused":
                    return
                time.sleep(.2)

        def elapsed():
            return round(time.monotonic() - started, 3)

        def progress(step, metrics, preview):
            store.update(rid, progress=step, elapsed=elapsed(), preview=preview,
                         point=dict(step=step, **metrics))

        def save(state):
            dest = WEIGHTS / (rid + ".pt")
            tmp = dest.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(dest)
            with store.lock:
                if store.get(rid)["status"] == "cancelled":
                    raise Cancelled
                store.update(rid, checkpoint=dest.name, parameters=state["parameters"],
                             trainable=state["trainable"], status="sampling", message="权重已保存，正在采样")

        try:
            device = config["device"]
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError("当前 PyTorch 无法使用 CUDA，请切换至 CPU 或自动选择。")
            with store.lock:
                if store.get(rid)["status"] == "cancelled":
                    return
                store.update(rid, status="running", device=device, message=f"正在准备数据与模型 · {device}")
            base = None
            if config["mode"] != "pretrain":
                base = torch.load(checkpoint(config["base"]), map_location="cpu", weights_only=True)
                if base["config"]["kind"] != "ar" or base["config"]["mode"] != "pretrain":
                    raise ValueError("基础模型必须是预训练字符模型")
            result = train(config, device, progress, check, save, base)
            with store.lock:
                if store.get(rid)["status"] != "cancelled":
                    store.update(rid, result=result, status="done", message="训练与采样完成", elapsed=elapsed())
        except Cancelled:
            pass
        except Exception as exc:
            with store.lock:
                if store.get(rid)["status"] != "cancelled":
                    store.update(rid, status="failed", elapsed=elapsed(), message=str(exc)[:800])


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    store.initialize()
    app.state.jobs = ThreadPoolExecutor(max_workers=1)
    yield
    with store.lock:
        for row in store.listing(None):
            if row["status"] in store.ACTIVE:
                store.update(row["id"], status="cancelled", message="服务关闭，可按原配置重跑")
    app.state.jobs.shutdown(wait=True, cancel_futures=True)


api = FastAPI(title="GenLab", lifespan=lifespan)
api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@api.get("/api/system")
def status():
    return system()


@api.get("/api/runs")
def runs():
    return [{k: v for k, v in row.items() if k not in ("preview", "history", "log")}
            | {"last": row["history"][-1] if row["history"] else None} for row in store.listing(None)]


@api.post("/api/runs", status_code=202)
def submit(config: Config):
    with store.lock:
        if sum(i["status"] in store.ACTIVE for i in store.listing(None)) >= 12:
            raise HTTPException(429, "训练队列已满")
        item = store.create(config.model_dump())
        api.state.jobs.submit(run_job, item["id"], item["config"])
    return item


@api.get("/api/runs/{rid}")
def detail(rid: str):
    return read_run(rid, True)


@api.get("/api/runs/{rid}/weights")
def weights(rid: str):
    return FileResponse(checkpoint(rid), filename=f"GenLab-{rid}.pt")


@api.post("/api/runs/{rid}/sample")
def generate(rid: str, options: Sampling):
    path = checkpoint(rid)
    if not compute.acquire(blocking=False):
        raise HTTPException(409, "训练或推理占用设备，请在任务结束后重新采样")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        c, vocab = state["config"], state["vocab"]
        device = "cuda" if torch.cuda.is_available() and c["device"] != "cpu" else "cpu"
        net = build(c, vocab)
        net.load_state_dict(state["model"])
        return sample(net.to(device), c, device, options.model_dump(), vocab)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        compute.release()


@api.post("/api/runs/{rid}/{action}")
def control(rid: str, action: Literal["pause", "resume", "cancel", "retry"]):
    with store.lock:
        item = read_run(rid)
        if action == "retry":
            return submit(Config(**item["config"]))
        allowed, status, msg = {
            "pause": (("running",), "paused", "已请求暂停，将在训练步之间暂停"),
            "resume": (("paused",), "running", "继续训练"),
            "cancel": (store.ACTIVE, "cancelled", "已取消任务")
        }[action]
        if item["status"] not in allowed:
            raise HTTPException(409, "当前状态无法执行该操作")
        return store.update(rid, status=status, message=msg)


@api.websocket("/ws/{rid}")
async def live(ws: WebSocket, rid: str):
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            row = await asyncio.to_thread(store.get, rid)
            await ws.send_json(row | {"system": system()})
            if row["status"] not in store.ACTIVE:
                await ws.close()
                break
            await asyncio.sleep(.45)
    except (WebSocketDisconnect, KeyError, OSError):
        return


@api.get("/api/runs/{rid}/report")
def report(rid: str):
    r = read_run(rid, True)
    c = r["config"]
    result = r.get("result", {})
    metrics = r["history"][-1] if r["history"] else {}
    body = [f"# GenLab · {c['kind']} / {c['dataset']}", "", f"实验编号 {rid}",
            f"状态 {r['status']} · 设备 {r.get('device', '—')} · 用时 {r['elapsed']} 秒",
            f"模型参数 {r.get('parameters', '—')} · 权重 {r.get('checkpoint', '—')}",
            "", "## 最后一次记录", "", json.dumps(metrics, ensure_ascii=False),
            f"采样用时 {result.get('ms', '—')} ms", "", "## 实验配置", "",
            "~~~json", json.dumps(c, indent=2, ensure_ascii=False), "~~~", "",
            "## 训练曲线数据", "", "| 更新步 | Loss |", "| --- | --- |"]
    body.extend(f"| {p['step']} | {p['loss']:.6g} |" for p in r["history"])
    body.extend(["", "## 复盘", "", "保持随机种子和数据集不变，改变一个参数。记录样本的变化，说明误差来源。",
                 "各模型优化目标不同，跨模型 Loss 数值不可直接排名。"])
    return PlainTextResponse("\n".join(body), headers={"Content-Disposition": f'attachment; filename="GenLab-{rid}.md"'})


@api.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@api.get("/vendor/{name}")
def vendor(name: Literal["react", "react-dom"]):
    return FileResponse(ROOT / "node_modules" / name / "umd" / (name + ".production.min.js"))


api.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")
