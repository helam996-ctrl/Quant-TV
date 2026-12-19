"""Phase 5 Playwright UI checks: Options Strategies tab (empty state + Data & Ledger view)."""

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


def test_phase5_options_and_7tab_inspector_ui() -> None:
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
            page.get_by_test_id("group-tab-options_strategies").click()
            page.get_by_test_id("options-tester-view").wait_for(state="visible", timeout=5000)
            page.get_by_test_id("options-empty-state").wait_for(state="visible", timeout=10000)
            gate_text = page.get_by_test_id("options-gate-status").inner_text()
            assert "EMPTY" in gate_text
            page.screenshot(path=str(SHOTS_DIR / "phase5_options_overview.png"))

            page.get_by_test_id("options-subtab-audit").click()
            page.wait_for_timeout(400)
            page.screenshot(path=str(SHOTS_DIR / "phase5_options_ledger.png"))

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert console_errors == [], f"Console errors detected: {console_errors}"
    assert page_errors == [], f"Page errors detected: {page_errors}"
