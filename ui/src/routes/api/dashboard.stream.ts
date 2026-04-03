import { existsSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

import { createFileRoute } from "@tanstack/react-router";

type StreamMeasurementRow = {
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

export const Route = createFileRoute("/api/dashboard/stream")({
  server: {
    handlers: {
      GET: async ({ request }) => {
        const dbPath = getDbPath();
        const url = new URL(request.url);
        const initialLastSeenAt = Number(
          url.searchParams.get("lastSeenAt") ?? "0"
        );
        const initialLastSeenId = url.searchParams.get("lastSeenId") ?? "";

        const encoder = new TextEncoder();
        let db: DatabaseSync | null = null;
        let lastSeenAt = Number.isFinite(initialLastSeenAt)
          ? initialLastSeenAt
          : 0;
        let lastSeenId = initialLastSeenId;
        let timer: ReturnType<typeof setInterval> | null = null;
        let heartbeat: ReturnType<typeof setInterval> | null = null;

        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            const sendEvent = (event: string, payload: unknown) => {
              controller.enqueue(
                encoder.encode(
                  `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`
                )
              );
            };

            const openDbIfNeeded = () => {
              if (db || !existsSync(dbPath)) {
                return;
              }

              db = new DatabaseSync(dbPath, { readOnly: true });
            };

            const poll = () => {
              try {
                openDbIfNeeded();
                if (!db) {
                  return;
                }

                const rows = db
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
                    WHERE
                      (m.measured_at > ?)
                      OR (m.measured_at = ? AND m.id > ?)
                    ORDER BY m.measured_at ASC, m.id ASC
                    LIMIT 100
                    `
                  )
                  .all(
                    lastSeenAt,
                    lastSeenAt,
                    lastSeenId
                  ) as Array<StreamMeasurementRow>;

                for (const row of rows) {
                  lastSeenAt = row.measured_at;
                  lastSeenId = row.id;
                  sendEvent("measurement", row);
                }
              } catch (error) {
                sendEvent("error", {
                  message:
                    error instanceof Error ? error.message : "Stream error",
                });
              }
            };

            sendEvent("connected", {
              dbPath,
              lastSeenAt,
              lastSeenId,
            });

            poll();
            timer = setInterval(poll, 1000);
            heartbeat = setInterval(() => {
              sendEvent("heartbeat", { now: Date.now() });
            }, 15000);

            request.signal.addEventListener("abort", () => {
              if (timer) clearInterval(timer);
              if (heartbeat) clearInterval(heartbeat);
              if (db) db.close();
              controller.close();
            });
          },
          cancel() {
            if (timer) clearInterval(timer);
            if (heartbeat) clearInterval(heartbeat);
            if (db) db.close();
          },
        });

        return new Response(stream, {
          headers: {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
          },
        });
      },
    },
  },
});
