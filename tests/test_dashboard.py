"""Unit tests for the live interactive v2_dashboard backend & log/ETA parsers."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("v2_dashboard", REPO_ROOT / "scripts" / "v2_dashboard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_dashboard"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_live_log_extracts_tqdm_bar_and_loss_curve(tmp_path: Path):
    mod = _load_dashboard_module()
    log = tmp_path / "v2_pipeline.log"
    log.write_text(
        "[RUN] controls:train_neutral_bf16_to_nf4\n"
        "Loading weights: 100%|██████████| 339/339 [00:01<00:00, 216.66it/s]\n"
        "Train (nf4) ep 1/3:   1%|▏         | 5/625 [00:06<12:12,  1.18s/it, loss=0.4689, lr=1.30e-05]\r"
        "Train (nf4) ep 1/3:   2%|▏         | 10/625 [00:11<11:46,  1.15s/it, loss=0.4431, lr=2.17e-05]\n"
        "Train (nf4) ep 3/3:  32%|███▏      | 200/625 [03:51<08:17,  1.17s/it, loss=0.2382, lr=4.77e-05]\r",
        encoding="utf-8",
    )

    parsed = mod.parse_live_log(log)
    bar = parsed["active_bar"]
    assert bar is not None
    assert bar["step_name"] == "controls:train_neutral_bf16_to_nf4"
    assert bar["epoch"] == 3
    assert bar["total_epochs"] == 3
    assert bar["current"] == 200
    assert bar["total"] == 625
    assert bar["loss"] == 0.2382
    assert bar["lr"] == "4.77e-05"
    assert bar["overall_pct"] > 75.0
    assert len(parsed["loss_curve"]) == 3
    assert parsed["loss_curve"][-1]["loss"] == 0.2382


def test_dashboard_http_endpoints_serve_html_and_json():
    mod = _load_dashboard_module()
    server = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(REPO_ROOT, "subliminal-v2"))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode()) == {"ok": True}

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode()
            assert "Subliminal-Quant v2" in html
            assert "/api/state" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert "status" in data and "results" in data and "eta" in data
            assert data["results"]["baselines"]["qwen7b_owl_b2b_pct"] == 25.2
    finally:
        server.shutdown()
        server.server_close()
