from datetime import timedelta

_STATE = {"session": None, "entry_comb": 0.0}


def on_bar(ctx):
    shifted = ctx.time - timedelta(hours=8)
    sess = shifted.date()
    mins = shifted.hour * 60 + shifted.minute
    if _STATE["session"] != sess:
        if ctx.positions:
            ctx.close(reason="EOD_SQUAREOFF")
        _STATE["session"] = sess
        _STATE["entry_comb"] = 0.0

    if ctx.positions:
        if mins >= 24 * 60 - 60:
            ctx.close(reason="EOD_SQUAREOFF")
            return
        cur_comb = 0.0
        for leg in ctx.positions:
            r = ctx.chain.get(leg.row.instrument_name)
            cur_comb += r.mark_price_usd if r else leg.row.mark_price_usd
        if _STATE["entry_comb"] > 0 and cur_comb >= _STATE["entry_comb"] * 1.40:
            ctx.close(reason="COMBINED_SL_40PCT")
        return

    if mins < 60 or mins >= 24 * 60 - 120 or ctx.chain.iv_rank(30) > 80.0:
        return

    calls = [r for r in ctx.chain.filter(option_type="C", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
    puts = [r for r in ctx.chain.filter(option_type="P", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
    if not calls or not puts:
        return
    c = min(calls, key=lambda r: abs(abs(r.delta) - 0.20))
    p = min(puts, key=lambda r: abs(abs(r.delta) - 0.20))
    ok1 = ctx.sell(c, qty=0.1, tag="comb_sl_c")
    ok2 = ctx.sell(p, qty=0.1, tag="comb_sl_p")
    if ok1 and ok2:
        _STATE["entry_comb"] = c.mark_price_usd + p.mark_price_usd
