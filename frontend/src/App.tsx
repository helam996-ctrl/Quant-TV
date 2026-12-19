import { useEffect, useState } from "react";
import {
  Activity,
  BarChart2,
  Calendar,
  Database,
  Filter,
  GitCompare,
  LayoutDashboard,
  ListOrdered,
  Plus,
  ShieldAlert,
} from "lucide-react";
import CompareView from "./components/CompareView";
import DataLedgerView from "./components/DataLedgerView";
import OptionsTesterView from "./components/OptionsTesterView";
import PerpTesterView from "./components/PerpTesterView";
import ResearchFunnelView from "./components/ResearchFunnelView";
import YearlyLiveSimView from "./components/YearlyLiveSimView";

interface ApiErrorPayload {
  error: string;
  detail: string;
  where: string;
}

interface HealthResponse {
  status: string;
  version: string;
  phase: number;
  deribit_trades_label: string;
  binance_assets_count: number;
}

interface StrategyGroupSummary {
  id: string;
  name: string;
  asset_class: "perp" | "options" | "spot" | "futures";
  tag_chip: string;
  is_builtin: boolean;
}

interface ShellPayload {
  health: HealthResponse;
  groups: StrategyGroupSummary[];
  live_broker: { enabled: boolean; message: string };
  trial_registry: { total_trials: number; active_strategies: number; deleted_strategies: number };
}

type RailSection = "chart" | "overview" | "performance" | "yearly" | "trades" | "funnel" | "ablation" | "data";

const RAIL_ITEMS: { key: RailSection; label: string; icon: JSX.Element }[] = [
  { key: "chart", label: "Chart & Inspector", icon: <Activity size={16} /> },
  { key: "overview", label: "Overview", icon: <LayoutDashboard size={16} /> },
  { key: "performance", label: "Performance Summary", icon: <BarChart2 size={16} /> },
  { key: "yearly", label: "Yearly & 1h Live Sim", icon: <Calendar size={16} /> },
  { key: "trades", label: "List of Trades", icon: <ListOrdered size={16} /> },
  { key: "funnel", label: "Research Funnel", icon: <Filter size={16} /> },
  { key: "ablation", label: "Ablation / Compare", icon: <GitCompare size={16} /> },
  { key: "data", label: "Data & Ledger", icon: <Database size={16} /> },
];

export default function App() {
  const [shell, setShell] = useState<ShellPayload | null>(null);
  const [err, setErr] = useState<ApiErrorPayload | null>(null);
  const [activeGroupId, setActiveGroupId] = useState<string>("options_strategies");
  const [defaultStratId, setDefaultStratId] = useState<string>("");
  const [activeSection, setActiveSection] = useState<RailSection>("overview");
  const [perpSubTab, setPerpSubTab] = useState<"overview" | "performance" | "trades">("overview");
  const [optSubTab, setOptSubTab] = useState<"charts" | "ledger" | "audit">("charts");

  const refreshShell = () => {
    fetch("/api/v1/shell")
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({
            error: `HTTP ${res.status}`,
            detail: res.statusText,
            where: "/api/v1/shell",
          }));
          throw body;
        }
        return (await res.json()) as ShellPayload;
      })
      .then((data) => setShell(data))
      .catch((e: unknown) => {
        if (typeof e === "object" && e !== null && "error" in e) {
          setErr(e as ApiErrorPayload);
        } else {
          setErr({ error: "FetchError", detail: String(e), where: "/api/v1/shell" });
        }
      });

    fetch("/api/v1/strategies")
      .then((r) => (r.ok ? r.json() : []))
      .then((list) => {
        if (Array.isArray(list) && list.length > 0) {
          const opts = list.filter((s: { asset_class?: string }) => s.asset_class === "options");
          const perps = list.filter((s: { asset_class?: string }) => s.asset_class === "perp");
          setDefaultStratId((perps[0] ?? list[0]).id ?? "");
          if (opts.length === 0 && perps.length > 0) {
            setActiveGroupId("perp_strategies");
          }
        } else {
          setDefaultStratId("");
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshShell();
  }, []);

  const handleRailClick = (key: RailSection) => {
    setActiveSection(key);
    if (key === "overview" || key === "chart") {
      setPerpSubTab("overview");
      setOptSubTab("charts");
    }
    if (key === "performance") setPerpSubTab("performance");
    if (key === "trades") {
      setPerpSubTab("trades");
      setOptSubTab("ledger");
    }
  };

  const groups = shell?.groups ?? [];
  const activeGroup = groups.find((g) => g.id === activeGroupId) ?? groups[0];

  return (
    <div className="tv-shell" data-testid="quanttv-shell">
      <header className="tv-topbar" data-testid="topbar">
        <div style={{ display: "flex", alignItems: "center", gap: 14, minWidth: 0 }}>
          <div className="tv-brand" data-testid="brand-logo">
            <Activity size={16} color="#2962ff" />
            <span>QUANTTV</span>
          </div>

          <nav className="tv-group-tabs" data-testid="strategy-group-tabs">
            {groups.map((g) => (
              <button
                key={g.id}
                type="button"
                data-testid={`group-tab-${g.id}`}
                className={`tv-group-pill ${activeGroup?.id === g.id ? "active" : ""}`}
                onClick={() => setActiveGroupId(g.id)}
              >
                {g.name}
              </button>
            ))}
            <button type="button" data-testid="add-group-btn" className="tv-group-pill" title="Create strategy group">
              <Plus size={13} />
            </button>
          </nav>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className="tv-pill green mono" data-testid="badge-deribit-trades">
            {shell?.health.deribit_trades_label ?? "API STANDBY"}
          </span>
          <span className="tv-pill amber mono" data-testid="badge-strategy-tag">
            {activeGroup?.tag_chip ?? "PHASE 0"}
          </span>
          <span className="tv-pill grey mono" data-testid="trial-registry-pill">
            TRIALS TESTED: {shell?.trial_registry.total_trials ?? 0}
          </span>
          <span className="tv-pill grey" data-testid="badge-live-broker">
            <ShieldAlert size={11} /> Live: {shell?.live_broker.message ?? "Not enabled"}
          </span>
        </div>
      </header>

      <div className="tv-workspace">
        <aside className="tv-rail" data-testid="icon-rail">
          {RAIL_ITEMS.map((item) => (
            <button
              key={item.key}
              type="button"
              data-testid={`rail-btn-${item.key}`}
              className={`tv-rail-btn ${activeSection === item.key ? "active" : ""}`}
              title={item.label}
              onClick={() => handleRailClick(item.key)}
            >
              {item.icon}
            </button>
          ))}
        </aside>

        <main className="tv-main" data-testid="main-content">
          {err && (
            <div className="tv-error-panel" data-testid="api-error-panel">
              <strong>{err.error}</strong> ({err.where}): {err.detail}
            </div>
          )}

          {activeSection === "data" ? (
            <DataLedgerView />
          ) : activeSection === "funnel" ? (
            <ResearchFunnelView strategyId={defaultStratId} />
          ) : activeSection === "yearly" ? (
            <YearlyLiveSimView strategyId={defaultStratId} />
          ) : activeSection === "ablation" ? (
            <CompareView strategyId={defaultStratId} />
          ) : activeGroup?.asset_class === "perp" &&
            (activeSection === "overview" ||
              activeSection === "chart" ||
              activeSection === "performance" ||
              activeSection === "trades") ? (
            <PerpTesterView
              activeSubTab={perpSubTab}
              onChangeSubTab={(t) => {
                setPerpSubTab(t);
                setActiveSection(t);
              }}
              onStrategyDeleted={() => refreshShell()}
            />
          ) : activeGroup?.asset_class === "options" &&
            (activeSection === "overview" ||
              activeSection === "chart" ||
              activeSection === "performance" ||
              activeSection === "trades") ? (
            <OptionsTesterView
              groupId={activeGroup.id}
              activeSubTab={optSubTab}
              onChangeSubTab={(t) => {
                setOptSubTab(t);
                setActiveSection(t === "ledger" ? "trades" : t === "audit" ? "data" : "overview");
              }}
              onStrategyDeleted={() => refreshShell()}
            />
          ) : (
            <div className="tv-card" data-testid="empty-phase0-panel">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <strong style={{ fontSize: 14 }}>
                {`${activeGroup?.name ?? "QuantTV"} — ${RAIL_ITEMS.find((r) => r.key === activeSection)?.label}`}
              </strong>
              <span className="tv-pill blue mono">PHASE {shell?.health.phase ?? 0}</span>
            </div>
              <div className="muted" style={{ lineHeight: 1.5 }}>
              QuantTV v2 Shell ready. No engine runs executed yet (empty state, zero mock numbers).
              API v{shell?.health.version ?? "2.0.0"} | Binance Assets:{" "}
              <span className="mono">{shell?.health.binance_assets_count ?? 0}</span> | Live Trading:{" "}
              <span>{shell?.live_broker.message ?? "Not enabled"}</span>
            </div>
          </div>
          )}
        </main>
      </div>
    </div>
  );
}
