def on_bar(ctx):
    # Check 90% SL or exit 2h before expiry
    for leg in list(ctx.positions):
        cur = ctx.chain.get(leg.row.instrument_name)
        if cur and cur.dte <= 0.10:
            ctx.close(leg, reason="PRE_EXPIRY_GAMMA_EXIT")
        elif cur and cur.mark_price_usd >= leg.entry_fill_usd * 1.90:
            ctx.close(leg, reason="SL_90PCT")

    if ctx.positions:
        return
    if ctx.chain.iv_rank(30) > 80.0:
        return

    # Enter ~2 days (1.5..2.5 DTE) before 08:00 UTC expiry
    calls = [r for r in ctx.chain.filter(option_type="C", dte_min=1.5, dte_max=2.5) if r.mark_price_usd > 0]
    puts = [r for r in ctx.chain.filter(option_type="P", dte_min=1.5, dte_max=2.5) if r.mark_price_usd > 0]
    if not calls or not puts:
        return
    c = min(calls, key=lambda r: abs(abs(r.delta) - 0.25))
    p = min(puts, key=lambda r: abs(abs(r.delta) - 0.25))
    ctx.sell(c, qty=0.1, tag="exp_decay_c")
    ctx.sell(p, qty=0.1, tag="exp_decay_p")
