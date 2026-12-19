from datetime import timedelta

_STATE = {"session": None, "ref_c": None, "ref_p": None, "c_name": None, "p_name": None, "entered_c": False, "entered_p": False, "be_trail": False}


def on_bar(ctx):
    shifted = ctx.time - timedelta(hours=8)
    sess = shifted.date()
    mins = shifted.hour * 60 + shifted.minute
    if _STATE["session"] != sess:
        if ctx.positions:
            ctx.close(reason="EOD_SQUAREOFF")
        _STATE.update({"session": sess, "ref_c": None, "ref_p": None, "c_name": None, "p_name": None, "entered_c": False, "entered_p": False, "be_trail": False})
        calls = [r for r in ctx.chain.filter(option_type="C", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
        puts = [r for r in ctx.chain.filter(option_type="P", dte_min=0.8, dte_max=7.0) if r.mark_price_usd > 0]
        if calls and puts:
            c = min(calls, key=lambda r: (r.dte, abs(r.strike - ctx.spot)))
            same_p = [p for p in puts if p.expiry == c.expiry]
            if same_p:
                p = min(same_p, key=lambda r: abs(r.strike - c.strike))
                _STATE["c_name"], _STATE["ref_c"] = c.instrument_name, c.mark_price_usd
                _STATE["p_name"], _STATE["ref_p"] = p.instrument_name, p.mark_price_usd
        return

    if mins >= 24 * 60 - 60:
        if ctx.positions:
            ctx.close(reason="EOD_SQUAREOFF")
        return

    for leg in list(ctx.positions):
        r = ctx.chain.get(leg.row.instrument_name)
        if not r:
            continue
        sl_mult = 1.0 if _STATE["be_trail"] else 1.40
        if r.mark_price_usd >= leg.entry_fill_usd * sl_mult:
            ctx.close(leg, reason="MOM_SL_BE" if _STATE["be_trail"] else "MOM_SL_40PCT")
            _STATE["be_trail"] = True

    if mins < 24 * 60 - 120:
        if not _STATE["entered_c"] and _STATE["c_name"] and _STATE["ref_c"]:
            c = ctx.chain.get(_STATE["c_name"])
            if c and c.mark_price_usd <= _STATE["ref_c"] * 0.90:
                if ctx.sell(c, qty=0.1, tag="mom_sell_c"):
                    _STATE["entered_c"] = True
        if not _STATE["entered_p"] and _STATE["p_name"] and _STATE["ref_p"]:
            p = ctx.chain.get(_STATE["p_name"])
            if p and p.mark_price_usd <= _STATE["ref_p"] * 0.90:
                if ctx.sell(p, qty=0.1, tag="mom_sell_p"):
                    _STATE["entered_p"] = True
