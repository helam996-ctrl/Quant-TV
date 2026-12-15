import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from quant_studio.config import lock_pre_registered_criteria
from research.guard import get_git_commit

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(__file__).resolve().parent / "studio.db"
LEDGER_PATH = ROOT_DIR / "run_ledger.log"

DEFAULT_PERP_CODE = '''import pandas as pd

def signals(df, params):
    fast = int(params.get("fast", 12))
    slow = int(params.get("slow", 26))
    ema_f = df["close"].ewm(span=fast, adjust=False).mean()
    ema_s = df["close"].ewm(span=slow, adjust=False).mean()
    long_sig = ema_f > ema_s
    short_sig = ema_f < ema_s
    if params.get("use_hmm_filter", False) and "regime" in df.columns:
        allow_high = bool(params.get("allow_high_vol", False))
        if not allow_high:
            ok = df["regime"] != 2
            long_sig = long_sig & ok
            short_sig = short_sig & ok
    exit_sig = pd.Series(False, index=df.index)
    return {"long": long_sig, "short": short_sig, "exit": exit_sig}
'''

DEFAULT_OPTIONS_CODE = '''def on_bar(ctx):
    if ctx.positions:
        return
    if ctx.regime == 2:
        return
    calls = ctx.chain.filter(option_type="C", dte_min=5, dte_max=14)
    puts = ctx.chain.filter(option_type="P", dte_min=5, dte_max=14)
    if not calls or not puts:
        return
    c = min(calls, key=lambda r: abs(abs(r.delta) - 0.25))
    p = min(puts, key=lambda r: abs(abs(r.delta) - 0.25))
    ctx.sell(c.instrument_name, qty=0.1, tag="short_strangle_call")
    ctx.sell(p.instrument_name, qty=0.1, tag="short_strangle_put")
'''


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(obj: Any) -> str:
    raw = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    p = db_path or DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p))
    con.row_factory = sqlite3.Row
    return con


def init_db(db_path: Optional[Path] = None) -> None:
    con = _connect(db_path)
    try:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS strategies (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, asset_class TEXT NOT NULL,
                code TEXT NOT NULL, params_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS variants (
                id TEXT PRIMARY KEY, strategy_id TEXT NOT NULL, variant_index INTEGER NOT NULL,
                code_hash TEXT NOT NULL, config_hash TEXT NOT NULL, code TEXT NOT NULL,
                params_json TEXT NOT NULL, data_range TEXT NOT NULL, cost_settings_json TEXT NOT NULL,
                git_commit TEXT NOT NULL, timestamp TEXT NOT NULL, summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trial_counts (
                strategy_id TEXT PRIMARY KEY, variants_tried INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        cur = con.execute("SELECT COUNT(*) FROM strategies").fetchone()
        if cur and cur[0] == 0:
            now = _utc_now()
            con.execute(
                "INSERT INTO strategies VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("perp_ema_cross", "EMA Crossover (Perp)", "perp", DEFAULT_PERP_CODE, json.dumps({"fast": 12, "slow": 26, "use_hmm_filter": False}), now, now),
            )
            con.execute(
                "INSERT INTO strategies VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("opt_short_strangle", "25-Delta Short Strangle (Bybit Fees)", "options", DEFAULT_OPTIONS_CODE, json.dumps({"target_delta": 0.25}), now, now),
            )
        con.commit()
    finally:
        con.close()


def list_strategies(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    con = _connect(db_path)
    try:
        rows = con.execute(
            "SELECT s.*, COALESCE(t.variants_tried, 0) AS variants_tried FROM strategies s LEFT JOIN trial_counts t ON s.id = t.strategy_id ORDER BY s.updated_at DESC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            out.append(d)
        return out
    finally:
        con.close()


def save_strategy(
    name: str,
    asset_class: str,
    code: str,
    params: Optional[Dict[str, Any]] = None,
    strategy_id: Optional[str] = None,
    record_on_save: bool = True,
    db_path: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
) -> Dict[str, Any]:
    init_db(db_path)
    sid = strategy_id or f"{asset_class}_{uuid.uuid4().hex[:8]}"
    now = _utc_now()
    p_dict = params or {}
    p_json = json.dumps(p_dict)
    con = _connect(db_path)
    new_entry = None
    try:
        existing = con.execute("SELECT id, created_at, code, params_json FROM strategies WHERE id = ?", (sid,)).fetchone()
        created = existing["created_at"] if existing else now
        if existing and (existing["code"] != code or existing["params_json"] != p_json):
            old_hash = _sha256(existing["code"])[:16]
            latest = con.execute("SELECT code_hash FROM variants WHERE strategy_id = ? ORDER BY variant_index DESC LIMIT 1", (sid,)).fetchone()
            if not latest or latest["code_hash"] != old_hash:
                _insert_variant(con, sid, existing["code"], json.loads(existing["params_json"] or "{}"), "backup_before_overwrite", {}, {"event": "backup"}, now)
        con.execute(
            """
            INSERT INTO strategies (id, name, asset_class, code, params_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET name=excluded.name, asset_class=excluded.asset_class, code=excluded.code, params_json=excluded.params_json, updated_at=excluded.updated_at
            """,
            (sid, name, asset_class, code, p_json, created, now),
        )
        if record_on_save:
            new_entry = _insert_variant(con, sid, code, p_dict, "saved_variant", {}, {"event": "save"}, now)
        cnt_row = con.execute("SELECT variants_tried FROM trial_counts WHERE strategy_id = ?", (sid,)).fetchone()
        vt = int(cnt_row["variants_tried"]) if cnt_row else 0
        con.commit()
    finally:
        con.close()

    if new_entry is not None:
        with (ledger_path or LEDGER_PATH).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(new_entry, default=str) + "\n")
    return {"id": sid, "name": name, "asset_class": asset_class, "code": code, "params": p_dict, "variants_tried": vt, "created_at": created, "updated_at": now}


def _insert_variant(con, sid, code, params, data_range, cost_settings, summary, now):
    ch = _sha256(code)[:16]
    cfgh = _sha256({"params": params, "data_range": data_range, "cost_settings": cost_settings})[:16]
    gc = get_git_commit()
    row = con.execute("SELECT variants_tried FROM trial_counts WHERE strategy_id = ?", (sid,)).fetchone()
    v_idx = (int(row["variants_tried"]) if row else 0) + 1
    con.execute("INSERT INTO trial_counts (strategy_id, variants_tried) VALUES (?, ?) ON CONFLICT(strategy_id) DO UPDATE SET variants_tried = excluded.variants_tried", (sid, v_idx))
    vid = f"{sid}_v{v_idx}_{ch[:6]}"
    con.execute(
        "INSERT INTO variants VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (vid, sid, v_idx, ch, cfgh, code, json.dumps(params), data_range, json.dumps(cost_settings), gc, now, json.dumps(summary, default=str)),
    )
    return {"timestamp": now, "strategy_id": sid, "variant_id": vid, "variant_index": v_idx, "code_hash": ch, "config_hash": cfgh, "git_commit": gc, "data_range": data_range, "cost_settings": cost_settings, "summary": summary}


def record_variant(strategy_id: str, code: str, params: Dict[str, Any], data_range: str, cost_settings: Dict[str, Any], summary: Dict[str, Any], db_path: Optional[Path] = None, ledger_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    lock_pre_registered_criteria()
    con = _connect(db_path)
    try:
        entry = _insert_variant(con, strategy_id, code, params, data_range, cost_settings, summary, _utc_now())
        con.commit()
    finally:
        con.close()
    with (ledger_path or LEDGER_PATH).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    return entry


def list_variants(strategy_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    con = _connect(db_path)
    try:
        rows = con.execute("SELECT * FROM variants WHERE strategy_id = ? ORDER BY variant_index DESC", (strategy_id,)).fetchall()
        cnt = con.execute("SELECT variants_tried FROM trial_counts WHERE strategy_id = ?", (strategy_id,)).fetchone()
        vt = int(cnt["variants_tried"]) if cnt else len(rows)
        items = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            d["cost_settings"] = json.loads(d.pop("cost_settings_json"))
            d["summary"] = json.loads(d.pop("summary_json"))
            items.append(d)
        return {"strategy_id": strategy_id, "variants_tried": vt, "variants": items}
    finally:
        con.close()


def delete_strategy(strategy_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    con = _connect(db_path)
    try:
        con.execute("DELETE FROM variants WHERE strategy_id = ?", (strategy_id,))
        cur = con.execute("DELETE FROM strategies WHERE id = ?", (strategy_id,))
        con.commit()
        return {"deleted": cur.rowcount > 0, "strategy_id": strategy_id}
    finally:
        con.close()
