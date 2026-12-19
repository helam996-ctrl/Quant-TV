export function fmtSignedUsd(value: number | null | undefined, decimals = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const zeroCutoff = 0.5 * Math.pow(10, -decimals);
  const v = Math.abs(value) < zeroCutoff ? 0 : value;
  const sign = v > 0 ? "+" : v < 0 ? "-" : "";
  return `${sign}$${Math.abs(v).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`;
}

export function fmtSignedPct(value: number | null | undefined, decimals = 2, signed = true): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const zeroCutoff = 0.5 * Math.pow(10, -decimals);
  const v = Math.abs(value) < zeroCutoff ? 0 : value;
  if (v < 0) return `-${Math.abs(v).toFixed(decimals)}%`;
  if (signed && v > 0) return `+${v.toFixed(decimals)}%`;
  return `${v.toFixed(decimals)}%`;
}

export function fmtUtcTimestamp(secOrMs: number | null | undefined): string {
  if (secOrMs === null || secOrMs === undefined || !Number.isFinite(secOrMs)) return "—";
  const ms = Math.abs(secOrMs) > 1e11 ? secOrMs : secOrMs * 1000;
  return new Date(ms).toISOString().replace("T", " ").slice(0, 16);
}

