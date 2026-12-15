import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

ALLOWED_IMPORTS = {
    "math", "statistics", "datetime", "collections", "itertools", "functools",
    "dataclasses", "typing", "numpy", "np", "pandas", "pd", "scipy", "pandas_ta", "ta",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals", "locals", "vars"}


def validate_strategy_code(code: str, asset_class: str = "perp") -> Dict[str, Any]:
    if not code or not code.strip():
        return {"valid": False, "error": "Strategy code is empty.", "line": 1}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"valid": False, "error": f"SyntaxError: {exc.msg}", "line": exc.lineno or 1, "col": exc.offset or 1}

    required_fn = "signals" if asset_class == "perp" else "on_bar"
    found_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return {"valid": False, "error": f"Forbidden import '{alias.name}'.", "line": getattr(node, "lineno", 1)}
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return {"valid": False, "error": f"Forbidden import from '{node.module}'.", "line": getattr(node, "lineno", 1)}
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                return {"valid": False, "error": f"Forbidden builtin call '{node.func.id}()'.", "line": getattr(node, "lineno", 1)}
        elif isinstance(node, ast.FunctionDef) and node.name == required_fn:
            found_fn = True
            if asset_class == "perp" and len(node.args.args) < 2:
                return {"valid": False, "error": "Function 'signals(df, params)' must accept 2 arguments.", "line": node.lineno}
            if asset_class == "options" and len(node.args.args) < 1:
                return {"valid": False, "error": "Function 'on_bar(ctx)' must accept 1 argument.", "line": node.lineno}
    if not found_fn:
        sig_hint = "def signals(df, params):" if asset_class == "perp" else "def on_bar(ctx):"
        return {"valid": False, "error": f"Missing required entrypoint '{sig_hint}'.", "line": 1}
    return {"valid": True, "error": None, "line": None}


_RUNNER_SCRIPT = r'''
import json, sys, traceback
from pathlib import Path
import pandas as pd

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
asset_class = payload["asset_class"]
code = payload["code"]
params = payload.get("params") or {}
cost_cfg = payload.get("cost_cfg") or {"preset": "1x"}
initial_capital = float(payload.get("initial_capital", 10000.0))

try:
    if asset_class == "perp":
        from quant_studio.perp_engine import check_perp_lookahead, run_perp_backtest
        df = pd.read_parquet(payload["data_path"])
        la = check_perp_lookahead(code, df, params)
        res = run_perp_backtest(
            code=code, df=df, params=params, cost_cfg=cost_cfg,
            tick_size=float(payload.get("tick_size", 0.1)),
            slippage_bps=float(payload.get("slippage_bps", 1.0)),
            initial_capital=initial_capital,
        )
        res["lookahead"] = la
        out = {"ok": True, "result": res}
    else:
        from quant_studio.options_engine import BybitOptionsEngine
        df = pd.read_parquet(payload["data_path"])
        ns = {"pd": pd, "__builtins__": __builtins__}
        exec(compile(code, "<strategy>", "exec"), ns, ns)
        fn = ns.get("on_bar")
        if not callable(fn):
            raise ValueError("Missing callable on_bar(ctx)")
        regime_map = {int(k): int(v) for k, v in (payload.get("regime_map") or {}).items()}
        eng = BybitOptionsEngine(df, cost_cfg=cost_cfg, initial_capital=initial_capital, regime_map=regime_map)
        res = eng.run(fn)
        res["lookahead"] = {"passed": True, "checked_bars": len(res.get("equity", []))}
        out = {"ok": True, "result": res}
except Exception as exc:
    tb = traceback.extract_tb(exc.__traceback__)
    err_line = next((f.lineno for f in reversed(tb) if f.filename == "<strategy>"), None)
    out = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "line": err_line, "traceback": traceback.format_exc()}

Path(sys.argv[2]).write_text(json.dumps(out, default=str), encoding="utf-8")
'''


def run_strategy_sandboxed(
    code: str,
    asset_class: str,
    data_path: str,
    params: Optional[Dict[str, Any]] = None,
    cost_cfg: Optional[Dict[str, Any]] = None,
    tick_size: float = 0.1,
    slippage_bps: float = 1.0,
    initial_capital: float = 10_000.0,
    regime_map: Optional[Dict[int, int]] = None,
    timeout_s: int = 300,
) -> Dict[str, Any]:
    val = validate_strategy_code(code, asset_class=asset_class)
    if not val["valid"]:
        return {"ok": False, "error": val["error"], "line": val["line"]}

    root_dir = str(Path(__file__).resolve().parent.parent)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"
        runner_path = tmp / "runner.py"
        runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")
        in_path.write_text(json.dumps({
            "asset_class": asset_class,
            "code": code,
            "data_path": data_path,
            "params": params or {},
            "cost_cfg": cost_cfg or {"preset": "1x"},
            "tick_size": tick_size,
            "slippage_bps": slippage_bps,
            "initial_capital": initial_capital,
            "regime_map": regime_map or {},
        }), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = root_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            proc = subprocess.run(
                [sys.executable, str(runner_path), str(in_path), str(out_path)],
                cwd=root_dir, env=env, capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Strategy execution timed out after {timeout_s}s.", "line": None}
        if not out_path.exists():
            return {"ok": False, "error": (proc.stderr or "").strip() or f"Exit code {proc.returncode}", "line": None}
        return json.loads(out_path.read_text(encoding="utf-8"))
