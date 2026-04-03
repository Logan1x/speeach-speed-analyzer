import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useState } from "react";

type Measurement = {
  id: string;
  measured_at: number;
  current_wpm: number;
  average_wpm: number;
  speed_zone: string;
  latest_text: string | null;
  alert_triggered: number;
  mode: string;
  model_arch: string;
};

type DashboardResponse = {
  dbPath: string;
  available: boolean;
  summary: {
    sessionCount: number;
    measurementCount: number;
    alertCount: number;
    averageWpm: number | null;
  };
  zones: Array<{ speed_zone: string; count: number }>;
  recentMeasurements: Array<Measurement>;
};

export const Route = createFileRoute("/")({
  ssr: false,
  loader: async () => {
    const response = await fetch("/api/dashboard");
    if (!response.ok) {
      throw new Error("Failed to load dashboard data");
    }
    return (await response.json()) as DashboardResponse;
  },
  component: Home,
});

function formatWhen(epochMs: number) {
  return new Intl.DateTimeFormat("en", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    month: "short",
    day: "numeric",
  }).format(new Date(epochMs));
}

function formatZone(zone: string) {
  return zone
    .replaceAll("_", " ")
    .replace(/\b\w/g, (match) => match.toUpperCase());
}

function formatWpm(value: number | null | undefined) {
  if (value === null || value === undefined) {
    return "--";
  }

  return new Intl.NumberFormat("en", {
    maximumFractionDigits: 1,
  }).format(value);
}

function applyMeasurementUpdate(
  current: DashboardResponse,
  incoming: Measurement
): DashboardResponse {
  if (current.recentMeasurements.some((row) => row.id === incoming.id)) {
    return current;
  }

  const recentMeasurements = [incoming, ...current.recentMeasurements].slice(
    0,
    50
  );

  const previousCount = current.summary.measurementCount;
  const previousAverage = current.summary.averageWpm ?? 0;
  const measurementCount = previousCount + 1;
  const averageWpm = Number(
    (
      (previousAverage * previousCount + incoming.current_wpm) /
      measurementCount
    ).toFixed(1)
  );

  const zonesMap = new Map(
    current.zones.map((zone) => [zone.speed_zone, zone.count])
  );
  zonesMap.set(
    incoming.speed_zone,
    (zonesMap.get(incoming.speed_zone) ?? 0) + 1
  );
  const zones = Array.from(zonesMap.entries())
    .map(([speed_zone, count]) => ({ speed_zone, count }))
    .sort((a, b) => b.count - a.count);

  return {
    ...current,
    available: true,
    summary: {
      ...current.summary,
      measurementCount,
      alertCount:
        current.summary.alertCount + (incoming.alert_triggered ? 1 : 0),
      averageWpm,
    },
    zones,
    recentMeasurements,
  };
}

function Home() {
  const initialData = Route.useLoaderData();
  const [data, setData] = useState<DashboardResponse>(initialData);
  const latestMeasurement = data.recentMeasurements[0];
  const liveValue = latestMeasurement?.current_wpm ?? data.summary.averageWpm;
  const liveAverage = data.summary.averageWpm;
  const lastUpdatedLabel = latestMeasurement
    ? formatWhen(latestMeasurement.measured_at)
    : "Waiting for the first sample";

  useEffect(() => {
    setData(initialData);
  }, [initialData]);

  useEffect(() => {
    const firstRow = initialData.recentMeasurements[0];
    const cursor = firstRow
      ? { lastSeenAt: firstRow.measured_at, lastSeenId: firstRow.id }
      : { lastSeenAt: 0, lastSeenId: "" };

    const params = new URLSearchParams({
      lastSeenAt: String(cursor.lastSeenAt),
      lastSeenId: cursor.lastSeenId,
    });

    const source = new EventSource(
      `/api/dashboard/stream?${params.toString()}`
    );

    source.addEventListener("measurement", (event) => {
      const row = JSON.parse((event as MessageEvent).data) as Measurement;
      setData((current) => applyMeasurementUpdate(current, row));
    });

    return () => {
      source.close();
    };
  }, [initialData]);

  return (
    <div className="dashboard-shell">
      <section className="hero">
        <p className="hero-kicker">Speech Speed Analyzer</p>
        <h1>Live pacing dashboard</h1>
        <p className="hero-subtitle">
          Local logs from <code>{data.dbPath}</code>.
        </p>

        <div className="live-card" aria-label="Current speech status">
          <div className="live-card-main">
            <span className="live-label">Current WPM</span>
            <strong className="live-value">{formatWpm(liveValue)}</strong>
            <p className="live-caption">
              {latestMeasurement
                ? "Latest speech sample"
                : "Waiting for live data"}
            </p>
          </div>

          <div className="live-card-side">
            <div className="stream-chip">
              <span className="status-dot" aria-hidden="true" />
              <span>Streaming measurements</span>
            </div>
            <div className="live-stats">
              <div className="live-stats-row">
                <div>
                  <span className="live-meta-label">Average WPM</span>
                  <strong className="live-meta-value">
                    {formatWpm(liveAverage)}
                  </strong>
                </div>
                <div>
                  <span className="live-meta-label">Alerts</span>
                  <strong className="live-meta-value">
                    {data.summary.alertCount}
                  </strong>
                </div>
              </div>
              <div>
                <span className="live-meta-label">Last update</span>
                <strong className="live-meta-value">{lastUpdatedLabel}</strong>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="table-wrap">
        <h2>Recent Measurements</h2>
        {data.recentMeasurements.length === 0 ? (
          <p className="muted">
            No measurement rows yet. Start speaking to populate logs.
          </p>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Current</th>
                  <th>Average</th>
                  <th>Zone</th>
                  <th>Alert</th>
                  <th>Mode / Model</th>
                  <th>Latest Text</th>
                </tr>
              </thead>
              <tbody>
                {data.recentMeasurements.map((row) => (
                  <tr key={row.id} className={row.id === latestMeasurement?.id ? "is-latest" : ""}>
                    <td className="table-time">{formatWhen(row.measured_at)}</td>
                    <td className="numeric">{formatWpm(row.current_wpm)}</td>
                    <td className="numeric">{formatWpm(row.average_wpm)}</td>
                    <td>
                      <span className="badge">
                        {formatZone(row.speed_zone)}
                      </span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          row.alert_triggered
                            ? "badge--alert"
                            : "badge--quiet"
                        }`}
                      >
                        {row.alert_triggered ? "Triggered" : "Clear"}
                      </span>
                    </td>
                    <td className="mode-cell">
                      {row.mode} / {row.model_arch}
                    </td>
                    <td className="latest-text" title={row.latest_text ?? undefined}>
                      {row.latest_text ?? "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
