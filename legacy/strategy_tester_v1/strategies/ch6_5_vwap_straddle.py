from datetime import timedelta

_STATE = {"session": None, "cum_pv": 0.0, "cum_vol": 0.0, "trades_today": 0, "c_name": None, "p_name": None}


def on_bar(ctx):
    shifted = ctx.time - timedelta(hours=8)
    sess = shifted.date()
    mins = shifted.hour * 60 + shifted.minute
    if _STATE["session"] != sess:
        if ctx.positions:
            ctx.close(reason="SESSION_ROLLOVER_EXIT")
        _STATE.update({"session": sess, "cum_pv": 0.0, "cum_vol": 0.0, "trades_today": 0, "c_name": None, "p_name": None})

    calls = [r for r in ctx.chain.filter(option_type="C", dte_min=0.5, dte_max=10.0) if r.mark_price_usd > 0]
    puts = [r for r in ctx.chain.filter(option_type="P", dte_min=0.5, dte_max=10.0) if r.mark_price_usd > 0]
    if not calls or not puts:
        return
    c = min(calls, key=lambda r: (r.dte, abs(r.strike - ctx.spot)))
    same_p = [p for p in puts if p.expiry == c.expiry]
    if not same_p:
        return
    p = min(same_p, key=lambda r: abs(r.strike - c.strike))

    comb = c.mark_price_usd + p.mark_price_usd
    vol = max(c.volume_24h + p.volume_24h, 1.0)
    _STATE["cum_pv"] += comb * vol
    _STATE["cum_vol"] += vol
    vwap = _STATE["cum_pv"] / _STATE["cum_vol"] if _STATE["cum_vol"] > 0 else comb

    if ctx.positions:
        co = ctx.chain.get(_STATE["c_name"]) if _STATE["c_name"] else c
        po = ctx.chain.get(_STATE["p_name"]) if _STATE["p_name"] else p
        cur = (co.mark_price_usd if co else c.mark_price_usd) + (po.mark_price_usd if po else p.mark_price_usd)
        if mins >= 24 * 60 - 60:
            ctx.close(reason="EOD_EXPIRY_SQUAREOFF")
        elif cur >= vwap:
            ctx.close(reason="VWAP_TOUCH_EXIT")
        return

    if _STATE["trades_today"] < 3 and 30 <= mins < 24 * 60 - 30 and comb <= vwap * 0.97:
        if ctx.sell(c, qty=0.1, tag="vwap_c") or ctx.sell(p, qty=0.1, tag="vwap_p"):
            _STATE["trades_today"] += 1
            _STATE["c_name"] = c.instrument_name
            _STATE["p_name"] = p.instrument_name
