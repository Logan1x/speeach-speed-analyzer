import { existsSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

import { createFileRoute } from "@tanstack/react-router";

type SummaryRow = {
  session_count: number;
  measurement_count: number;
  alert_count: number;
  average_wpm: number | null;
};

type ZoneRow = {
  speed_zone: string;
  count: number;
};

type MeasurementRow = {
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

function getDbPath() {
  if (process.env.SPEECH_ANALYZER_DB_PATH) {
    return process.env.SPEECH_ANALYZER_DB_PATH;
  }

  return path.resolve(process.cwd(), "..", "speech_analyzer.db");
}

export const Route = createFileRoute("/api/dashboard")({
  server: {
    handlers: {
      GET: async () => {
        const dbPath = getDbPath();

        if (!existsSync(dbPath)) {
          return Response.json({
            dbPath,
            available: false,
            summary: {
              sessionCount: 0,
              measurementCount: 0,
              alertCount: 0,
              averageWpm: null,
            },
            zones: [],
            recentMeasurements: [],
          });
        }

        const db = new DatabaseSync(dbPath, { readOnly: true });
        try {
          const summary = db
            .prepare(
              `
              SELECT
                (SELECT COUNT(*) FROM sessions) AS session_count,
                (SELECT COUNT(*) FROM measurements) AS measurement_count,
                (SELECT COUNT(*) FROM measurements WHERE alert_triggered = 1) AS alert_count,
                (SELECT ROUND(AVG(current_wpm), 1) FROM measurements) AS average_wpm
              `
            )
            .get() as SummaryRow;

          const zones = db
            .prepare(
              `
              SELECT speed_zone, COUNT(*) AS count
              FROM measurements
              GROUP BY speed_zone
              ORDER BY count DESC
              `
            )
            .all() as Array<ZoneRow>;

          const recentMeasurements = db
            .prepare(
              `
              SELECT
                m.id,
                m.measured_at,
                m.current_wpm,
                m.average_wpm,
                m.speed_zone,
                m.latest_text,
                m.alert_triggered,
                s.mode,
                s.model_arch
              FROM measurements m
              JOIN sessions s ON s.id = m.session_id
              ORDER BY m.measured_at DESC
              LIMIT 40
              `
            )
            .all() as Array<MeasurementRow>;

          return Response.json({
            dbPath,
            available: true,
            summary: {
              sessionCount: summary.session_count,
              measurementCount: summary.measurement_count,
              alertCount: summary.alert_count,
              averageWpm: summary.average_wpm,
            },
            zones,
            recentMeasurements,
          });
        } finally {
          db.close();
        }
      },
    },
  },
});
