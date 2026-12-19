import { useMemo, useRef, useState } from "react";
import {
  ColumnDef,
  SortingState,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import type { EngineTrade } from "../types/engine";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

interface Props {
  trades: EngineTrade[];
  selectedTradeId: number | null;
  onSelectTrade: (trade: EngineTrade) => void;
  filterPills?: string[];
  maxHeight?: number;
}

export default function TradesTable({
  trades,
  selectedTradeId,
  onSelectTrade,
  filterPills = ["All", "Long", "Short", "Winners", "Losers"],
  maxHeight = 360,
}: Props) {
  const [activeFilter, setActiveFilter] = useState("All");
  const [sorting, setSorting] = useState<SortingState>([]);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    switch (activeFilter) {
      case "Long":
        return trades.filter((t) => t.side === "long");
      case "Short":
        return trades.filter((t) => t.side === "short");
      case "Winners":
        return trades.filter((t) => t.net_pnl_usd > 0);
      case "Losers":
        return trades.filter((t) => t.net_pnl_usd <= 0);
      default:
        return trades;
    }
  }, [trades, activeFilter]);

  const columns = useMemo<ColumnDef<EngineTrade>[]>(
    () => [
      {
        accessorKey: "trade_id",
        header: "TRADE #",
        cell: (info) => <span className="muted mono">#{info.getValue<number>()}</span>,
      },
      {
        accessorKey: "side",
        header: "TYPE",
        cell: (info) => {
          const s = info.getValue<string>();
          return (
            <span className={s === "long" ? "pos" : "neg"} style={{ fontWeight: 700, textTransform: "capitalize" }}>
              {s}
            </span>
          );
        },
      },
      {
        accessorKey: "entry_time",
        header: "ENTRY TIME (UTC)",
        cell: (info) => <span className="mono">{info.getValue<string>()}</span>,
      },
      {
        accessorKey: "entry_price",
        header: "ENTRY",
        cell: (info) => <span className="mono">{info.getValue<number>().toFixed(2)}</span>,
      },
      {
        accessorKey: "stop_price",
        header: "SL",
        cell: (info) => {
          const v = info.getValue<number | null>();
          return <span className="mono muted">{v !== null ? v.toFixed(2) : "—"}</span>;
        },
      },
      {
        accessorKey: "tp_price",
        header: "TP",
        cell: (info) => {
          const v = info.getValue<number | null>();
          return <span className="mono muted">{v !== null ? v.toFixed(2) : "—"}</span>;
        },
      },
      {
        accessorKey: "exit_time",
        header: "EXIT TIME (UTC)",
        cell: (info) => <span className="mono">{info.getValue<string>()}</span>,
      },
      {
        accessorKey: "exit_price",
        header: "EXIT",
        cell: (info) => <span className="mono">{info.getValue<number>().toFixed(2)}</span>,
      },
      {
        accessorKey: "exit_reason",
        header: "EXIT REASON",
        cell: (info) => <span className="muted">{info.getValue<string>()}</span>,
      },
      {
        id: "fees_fund",
        header: "FEES+FUND",
        accessorFn: (row) => -(row.fee_usd + row.slippage_usd + row.delivery_fee_usd) + row.funding_usd,
        cell: (info) => {
          const v = info.getValue<number>();
          return <span className={`mono ${v >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(v)}</span>;
        },
      },
      {
        accessorKey: "net_pnl_usd",
        header: "NET P&L",
        cell: (info) => {
          const v = info.getValue<number>();
          return <span className={`mono ${v >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(v)}</span>;
        },
      },
      {
        accessorKey: "return_pct",
        header: "RET %",
        cell: (info) => {
          const v = info.getValue<number>();
          return <span className={`mono ${v >= 0 ? "pos" : "neg"}`}>{fmtSignedPct(v)}</span>;
        },
      },
      {
        accessorKey: "equity_after_usd",
        header: "EQUITY",
        cell: (info) => (
          <span className="mono">${info.getValue<number>().toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
        ),
      },
      {
        accessorKey: "holding_hours",
        header: "HOLD H",
        cell: (info) => <span className="mono muted">{info.getValue<number>().toFixed(1)}</span>,
      },
    ],
    []
  );

  const table = useReactTable({
    data: filtered,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  const rows = table.getRowModel().rows;
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 28,
    overscan: 12,
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="trades-table-panel">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {filterPills.map((pill) => (
            <button
              key={pill}
              type="button"
              data-testid={`trade-filter-${pill.toLowerCase()}`}
              className={`tv-subtab ${activeFilter === pill ? "active" : ""}`}
              onClick={() => setActiveFilter(pill)}
            >
              {pill}
            </button>
          ))}
        </div>
        <span className="muted" style={{ fontSize: 11 }}>
          Click any trade row to zoom candlestick chart to Entry, Exit, SL &amp; TP
        </span>
      </div>

      <div
        ref={scrollRef}
        style={{
          height: maxHeight,
          overflow: "auto",
          border: "1px solid var(--border)",
          borderRadius: 6,
          background: "var(--bg-panel)",
        }}
      >
        <table className="tv-table">
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((header) => (
                  <th
                    key={header.id}
                    onClick={header.column.getToggleSortingHandler()}
                    style={{ cursor: "pointer", userSelect: "none", whiteSpace: "nowrap" }}
                  >
                    {flexRender(header.column.columnDef.header, header.getContext())}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody>
            {virtualizer.getVirtualItems().length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="muted" style={{ textAlign: "center", padding: 20 }}>
                  No trades matching filter.
                </td>
              </tr>
            ) : (
              <>
                {virtualizer.getVirtualItems()[0].start > 0 && (
                  <tr style={{ height: virtualizer.getVirtualItems()[0].start }}>
                    <td colSpan={columns.length} />
                  </tr>
                )}
                {virtualizer.getVirtualItems().map((vRow) => {
                  const row = rows[vRow.index];
                  const t = row.original;
                  const active = selectedTradeId === t.trade_id;
                  return (
                    <tr
                      key={row.id}
                      data-testid={`trade-row-${t.trade_id}`}
                      onClick={() => onSelectTrade(t)}
                      style={{
                        cursor: "pointer",
                        background: active ? "rgba(41, 98, 255, 0.22)" : undefined,
                        height: 28,
                      }}
                    >
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id} style={{ whiteSpace: "nowrap" }}>
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  );
                })}
                {(() => {
                  const items = virtualizer.getVirtualItems();
                  const tail = items.length > 0 ? virtualizer.getTotalSize() - items[items.length - 1].end : 0;
                  return tail > 0 ? (
                    <tr style={{ height: tail }}>
                      <td colSpan={columns.length} />
                    </tr>
                  ) : null;
                })()}
              </>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
