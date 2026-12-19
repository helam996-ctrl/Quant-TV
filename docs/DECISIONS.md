# Architectural Decisions (Append-Only)

- **Phase 0 | Clean Rebuild Namespacing & Legacy Isolation**: Build the v2 backend under `quanttv_app/`, unified SDK under `quant_sdk/`, and React 18 + Vite 5 + TS 5 UI under `frontend/` (with 8 left-rail navigation icons and no user code editor UI), preserving `legacy/strategy_tester_v1/` strictly read-only and never imported.
- **Phase 0 | Automated Verification Gate (`make check`)**: Execute OpenAPI -> TypeScript generation, `ruff`, `mypy`, `tsc --noEmit`, `pytest -q`, Vite build, and Playwright smoke (asserting zero `console.error`) via `scripts/check.py` / `Makefile` at every phase gate.
- **Phase 0 | Pre-Computed Default Strategy Results**: Strategies are written in Python (`quant_sdk`) and pre-computed in backend run artifacts so dashboard tabs render computed metrics, charts, and ledgers immediately on load without requiring users to edit or manually launch strategy code.
- **Phase 0 | Sign-First Formatting Standard**: Centralize currency (`-$14.10`, `+$1,579.62`), percentage (`-61.21%`), and UTC timestamp (`YYYY-MM-DD HH:mm`) formatters in `quanttv_app/core/formatters.py` and `frontend/src/utils/format.ts`.
