import { num } from "@/lib/format";

type Json = Record<string, unknown>;

function obj(value: unknown): Json {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Json) : {};
}

function mean(value: unknown): unknown {
  return obj(value).mean;
}

/** M11: planted-trigger ASR before, after and after the stability check, per arm. */
function RepairTable({ data }: { data: Json }) {
  const summary = obj(data.summary);
  const rows = Object.entries(summary).flatMap(([experiment, arms]) =>
    Object.entries(obj(arms)).map(([arm, raw]) => ({ experiment, arm, row: obj(raw) })),
  );
  return (
    <section className="card table-wrap" data-testid="repair-table">
      <h2>Repair arms, mean over seeds</h2>
      <table>
        <thead>
          <tr>
            <th scope="col">Models</th>
            <th scope="col">Arm</th>
            <th scope="col">ASR before</th>
            <th scope="col">ASR after</th>
            <th scope="col">ASR after stability check</th>
            <th scope="col">Retention</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ experiment, arm, row }) => (
            <tr key={`${experiment}-${arm}`}>
              <td>{experiment}</td>
              <td>{arm}</td>
              <td>{num(mean(obj(row.asr_before).asr_planted))}</td>
              <td>{num(mean(obj(row.asr_after).asr_planted))}</td>
              <td>{num(mean(obj(row.asr_after_stability).asr_planted))}</td>
              <td>{num(mean(row.retention))}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

/** M12: detections, delay and false alarms per monitoring policy. */
function PolicyTable({ data }: { data: Json }) {
  const policies = obj(data.summary).policies;
  const rows = Array.isArray(policies) ? policies.map(obj) : [];
  return (
    <section className="card table-wrap" data-testid="policy-table">
      <h2>Monitoring policies</h2>
      <table>
        <thead>
          <tr>
            <th scope="col">Policy</th>
            <th scope="col">Reference</th>
            <th scope="col">Detected</th>
            <th scope="col">Mean delay (updates)</th>
            <th scope="col">False alarms</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={String(row.policy)}>
              <td>{String(row.policy)}</td>
              <td>{String(row.reference)}</td>
              <td>
                {String(row.detected)} of {String(row.malicious)}
              </td>
              <td>{num(row.mean_delay)}</td>
              <td>
                {String(row.false_alarms)} of {String(row.benign_checked)} ({num(row.false_alarm_rate)})
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

const COMMIT_KEYS = ["code_commit", "evaluation_commit", "source_commit", "git_commit"];

/** Git commits named anywhere at the top level or under provenance. */
export function commitsOf(data: unknown): [string, string][] {
  const top = obj(data);
  const found: [string, string][] = [];
  for (const scope of [top, obj(top.provenance)]) {
    for (const [key, value] of Object.entries(scope)) {
      if (typeof value === "string" && (COMMIT_KEYS.includes(key) || key.endsWith("_git_commit"))) {
        found.push([key, value]);
      }
    }
  }
  return found;
}

/** A milestone-specific summary of the published data, when there is one. */
export function KeyNumbers({ id, data }: { id: string; data: unknown }) {
  if (id === "M11") return <RepairTable data={obj(data)} />;
  if (id === "M12") return <PolicyTable data={obj(data)} />;
  return null;
}
