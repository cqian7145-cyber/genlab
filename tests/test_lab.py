"""Small real CPU runs with generated test images. No MNIST download or user DB writes."""
import math
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

scratch = tempfile.TemporaryDirectory(prefix="genlab-test-")
os.environ["GENLAB_HOME"] = scratch.name

from genlab import store
from genlab.engine import schedule, ode_step
from genlab.main import api
from genlab.models import RealNVP, CharGPT


class MathTests(unittest.TestCase):
    def test_coupling_round_trip(self):
        torch.manual_seed(42)
        net = RealNVP()
        x = torch.randn(32, 2)
        y, forward = net(x)
        z, inverse = net(y, inverse=True)
        torch.testing.assert_close(z, x, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(forward + inverse, torch.zeros(32), atol=1e-5, rtol=1e-5)

    def test_noise(self):
        for name in ("linear", "cosine"):
            a = schedule(100, name, "cpu")
            self.assertEqual(a.shape, (101,))
            self.assertEqual(a[0], 1)
            self.assertTrue((a[1:] < a[:-1]).all())
            self.assertGreater(a[-1], 0)
            self.assertLess(a[-1], .001)

    def test_solver(self):
        x = torch.ones(3, 2)
        f = lambda y, t: y
        t = torch.zeros(3)
        torch.testing.assert_close(ode_step(f, x, t, .5, "euler"), x * 1.5)
        torch.testing.assert_close(ode_step(f, x, t, .5, "heun"), x * 1.625)

    def test_causality(self):
        net = CharGPT(8).eval()
        logits, weights = net(torch.tensor([[1, 2, 3], [1, 2, 4]]), True)
        self.assertEqual(float(weights.detach().triu(1).sum()), 0)
        torch.testing.assert_close(logits[0, :2], logits[1, :2])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def submit(self, kind, dataset, **options):
        c = dict(kind=kind, dataset=dataset, updates=2, batch=4, steps=4, device="cpu", length=4)
        c.update(options)
        r = self.client.post("/api/runs", json=c)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["id"]

    def done(self, rid):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            r = self.client.get("/api/runs/" + rid).json()
            if r["status"] not in store.ACTIVE:
                self.assertEqual(r["status"], "done", r["message"])
                self.assertTrue(math.isfinite(r["history"][-1]["loss"]))
                self.assertEqual(r["progress"], r["config"]["updates"])
                return r
            time.sleep(.04)
        self.fail("CPU smoke test timed out")

    def test_core(self):
        cases = [("vae", "segments", "vae"), ("gan", "moons", "points"),
                 ("ddpm", "segments", "digits"), ("flow", "moons", "points"),
                 ("flow", "segments", "digits"), ("realnvp", "checker", "points"),
                 ("mlp", "xor", "xor"), ("ar", "text", "text")]
        for kind, dataset, expected in cases:
            with self.subTest(kind=kind, dataset=dataset):
                rid = self.submit(kind, dataset)
                row = self.done(rid)
                url = "/api/runs/" + rid
                self.assertEqual(row["result"]["type"], expected)
                self.assertGreater(len(self.client.get(url + "/weights").content), 100)
                self.assertIn(rid, self.client.get(url + "/report").text)
                s = self.client.post(url + "/sample", json={"steps":4,"length":4})
                self.assertEqual(s.status_code, 200)
                if "frames" in row["result"]:
                    self.assertEqual(row["result"]["frames"], s.json()["frames"])
                if kind == "ar":
                    for mode in ("sft", "lora"):
                        adapted = self.done(self.submit("ar", "text", mode=mode, base=rid))
                        if mode == "lora":
                            self.assertLess(adapted["trainable"], adapted["parameters"])

    def test_validation(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/system").status_code, 200)
        self.assertEqual(self.client.get("/api/runs/unknown").status_code, 404)
        for bad in ({"updates":0}, {"kind":"vae", "dataset":"moons"}, {"dataset":"draw"},
                    {"kind":"ar","dataset":"text","mode":"lora"}, {"lr":-1}, {"batch":99999}):
            self.assertEqual(self.client.post("/api/runs", json=bad).status_code, 422)

    def test_controls_and_watch(self):
        rid = self.submit("flow", "moons", updates=100000)
        url = "/api/runs/" + rid
        with self.client.websocket_connect("/ws/" + rid) as ws:
            for _ in range(12):
                row = ws.receive_json()
                if row["status"] == "running":
                    break
            self.assertEqual(row["status"], "running")
        for action, state in [("pause","paused"),("resume","running"),("cancel","cancelled")]:
            self.assertEqual(self.client.post(url + "/" + action).json()["status"], state)
        self.assertEqual(self.client.post(url + "/resume").status_code, 409)

    def test_failure_and_retry(self):
        with patch("genlab.engine.mnist", side_effect=RuntimeError("offline")):
            rid = self.submit("vae", "mnist")
            url = "/api/runs/" + rid
            for _ in range(100):
                if self.client.get(url).json()["status"] == "failed":
                    break
                time.sleep(.02)
            self.assertEqual(self.client.get(url).json()["message"], "offline")
        from genlab.data import segments
        with patch("genlab.engine.mnist", side_effect=segments):
            retry = self.client.post(url + "/retry").json()
            self.assertNotEqual(rid, retry["id"])
            self.done(retry["id"])


if __name__ == "__main__":
    unittest.main()
