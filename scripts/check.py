"""Unified Phase verification runner (`make check`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f">> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd or ROOT, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def _generate_openapi_and_ts() -> None:
    sys.path.insert(0, str(ROOT))
    from quanttv_app.main import app  # noqa: E402

    out_dir = ROOT / "frontend" / "src" / "types"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = ROOT / "docs" / "openapi.json"
    spec_path.write_text(json.dumps(app.openapi(), indent=2), encoding="utf-8")
    npx_bin = "npx.cmd" if sys.platform.startswith("win") else "npx"
    _run([npx_bin, "openapi-typescript", str(spec_path), "-o", str(out_dir / "api.ts")], cwd=ROOT / "frontend")


def main() -> int:
    _generate_openapi_and_ts()
    npm_bin = "npm.cmd" if sys.platform.startswith("win") else "npm"
    phase_tests = [str(p) for p in sorted((ROOT / "tests").glob("test_phase*.py"))]
    _run([sys.executable, "-m", "ruff", "check", "quant_sdk", "quanttv_app", "scripts/check.py", *phase_tests, "tests/ui"])
    _run([sys.executable, "-m", "mypy", "quant_sdk", "quanttv_app"])
    _run([npm_bin, "run", "typecheck"], cwd=ROOT / "frontend")
    _run([sys.executable, "-m", "pytest", "-q", *phase_tests])
    _run([npm_bin, "run", "build"], cwd=ROOT / "frontend")
    _run([sys.executable, "-m", "pytest", "-q", "tests/ui"])
    print("ALL CHECKS GREEN.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
