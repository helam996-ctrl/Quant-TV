from datetime import timedelta

_STATE = {"session": None, "trades_today": 0}


def on_bar(ctx):
    shifted = ctx.time - timedelta(hours=8)
    sess = shifted.date()
    mins = shifted.hour * 60 + shifted.minute
    if _STATE["session"] != sess:
        if ctx.positions:
            ctx.close(reason="EOD_SQUAREOFF")
        _STATE["session"] = sess
        _STATE["trades_today"] = 0

    if mins >= 24 * 60 - 60:
        if ctx.positions:
            ctx.close(reason="EOD_SQUAREOFF")
        return

    # Check 25% SL per leg and re-enter ATM of same type up to 3 trades/day
    stopped_types = []
    for leg in list(ctx.positions):
        r = ctx.chain.get(leg.row.instrument_name)
        if r and r.mark_price_usd >= leg.entry_fill_usd * 1.25:
            ctx.close(leg, reason="LEG_SL_25PCT")
            stopped_types.append(leg.row.option_type)

    for ot in stopped_types:
        if _STATE["trades_today"] < 3 and mins < 24 * 60 - 120:
            cands = [r for r in ctx.chain.filter(option_type=ot, dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
            if cands:
                atm = min(cands, key=lambda r: (r.dte, abs(r.strike - ctx.spot)))
                if ctx.sell(atm, qty=0.1, tag=f"reenter_{ot}"):
                    _STATE["trades_today"] += 1

    if not ctx.positions and _STATE["trades_today"] == 0 and 60 <= mins < 24 * 60 - 120:
        calls = [r for r in ctx.chain.filter(option_type="C", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
        puts = [r for r in ctx.chain.filter(option_type="P", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
        if calls and puts:
            c = min(calls, key=lambda r: (r.dte, abs(r.strike - ctx.spot)))
            same_p = [p for p in puts if p.expiry == c.expiry]
            if same_p:
                p = min(same_p, key=lambda r: abs(r.strike - c.strike))
                ctx.sell(c, qty=0.1, tag="theta_c")
                ctx.sell(p, qty=0.1, tag="theta_p")
                _STATE["trades_today"] = 1


