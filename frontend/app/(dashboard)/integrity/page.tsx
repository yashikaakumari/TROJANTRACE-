import type { Metadata } from "next";

import { FailureNotice } from "@/components/FailureNotice";
import { apiGet } from "@/lib/api";
import type { VerifyReport } from "@/lib/types";

export const metadata: Metadata = { title: "Log integrity" };

export default async function IntegrityPage() {
  const report = await apiGet<VerifyReport>("/verify");
  return (
    <>
      <h1>Log integrity</h1>
      <p className="lead">
        The API re-checks every record of the passport log: its hash, its link to the previous
        record, and its signature.
      </p>
      {!report.ok ? (
        <FailureNotice failure={report} />
      ) : (
        <section className="card">
          <p className={report.data.valid ? "ok" : "bad"} data-testid="verify-result">
            <strong>{report.data.valid ? "The log is intact." : "The log is broken."}</strong>
          </p>
          <dl className="facts">
            <dt>Records</dt>
            <dd>{report.data.length}</dd>
            <dt>Head hash</dt>
            <dd>
              <code>{report.data.head_hash}</code>
            </dd>
            {report.data.first_bad_seq !== null ? (
              <>
                <dt>First bad record</dt>
                <dd>{report.data.first_bad_seq}</dd>
              </>
            ) : null}
            {report.data.reason ? (
              <>
                <dt>Reason</dt>
                <dd>{report.data.reason}</dd>
              </>
            ) : null}
          </dl>
          <p className="label">
            A truncated log only shows up against a checkpoint taken earlier. Keep signed checkpoints
            (POST /checkpoints) outside the database.
          </p>
        </section>
      )}
    </>
  );
}
