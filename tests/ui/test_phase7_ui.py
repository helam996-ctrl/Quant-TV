"""Phase 7 Playwright UI check: Edge Discovery Lab, Component Ablation, Sensitivity, and DSR."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

from quanttv_app.main import app

ROOT = Path(__file__).resolve().parent.parent.parent
SHOTS_DIR = ROOT / "tests" / "ui" / "shots"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_phase7_edge_lab_ui() -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    console_errors: list[str] = []
    page_errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.get_by_test_id("rail-btn-ablation").click()
            page.get_by_test_id("deflated-sharpe-card").wait_for(state="visible", timeout=45000)
            page.get_by_test_id("edge-lab-ablation-table").wait_for(state="visible", timeout=15000)
            page.get_by_test_id("edge-lab-sensitivity-table").wait_for(state="visible", timeout=15000)
            page.get_by_test_id("edge-lab-loss-causes-table").wait_for(state="visible", timeout=15000)
            page.screenshot(path=str(SHOTS_DIR / "phase7_edge_lab.png"))

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert console_errors == [], f"Console errors detected: {console_errors}"
    assert page_errors == [], f"Page errors detected: {page_errors}"
