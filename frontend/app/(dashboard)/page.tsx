import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { Hash } from "@/components/Hash";
import { apiGet } from "@/lib/api";
import type { EvidenceEntry, ModelEntry, VerifyReport } from "@/lib/types";

export default async function OverviewPage() {
  const [models, verify, evidence] = await Promise.all([
    apiGet<ModelEntry[]>("/models"),
    apiGet<VerifyReport>("/verify"),
    apiGet<EvidenceEntry[]>("/evidence"),
  ]);
  return (
    <>
      <h1>Overview</h1>
      <p className="lead">What the platform holds right now, straight from the API.</p>
      <div className="grid">
        <section className="card" aria-labelledby="models-heading">
          <h2 id="models-heading">Registered models</h2>
          {models.ok ? (
            <>
              <div className="stat" data-testid="model-count">
                {models.data.length}
              </div>
              <div className="label">
                {models.data.reduce((sum, m) => sum + m.version_count, 0)} versions ·{" "}
                <Link href="/models">open the registry</Link>
              </div>
            </>
          ) : (
            <FailureNotice failure={models} />
          )}
        </section>
        <section className="card" aria-labelledby="log-heading">
          <h2 id="log-heading">Passport log</h2>
          {verify.ok ? (
            <>
              <div className={`stat ${verify.data.valid ? "ok" : "bad"}`} data-testid="log-status">
                {verify.data.valid ? "Intact" : "Broken"}
              </div>
              <div className="label">
                {verify.data.length} records · head <Hash value={verify.data.head_hash} /> ·{" "}
                <Link href="/integrity">details</Link>
              </div>
            </>
          ) : (
            <FailureNotice failure={verify} />
          )}
        </section>
        <section className="card" aria-labelledby="evidence-heading">
          <h2 id="evidence-heading">Published results</h2>
          {evidence.ok ? (
            <>
              <div className="stat">{evidence.data.filter((e) => e.available).length}</div>
              <div className="label">
                of {evidence.data.length} areas · <Link href="/evidence">see all</Link>
              </div>
            </>
          ) : (
            <FailureNotice failure={evidence} />
          )}
        </section>
      </div>
      <p className="notice">
        A valid passport shows that a model&apos;s files and history were not changed after they were
        recorded. It is not evidence that the model is free of backdoors.
      </p>
    </>
  );
}
