import { notFound } from "next/navigation";

import { FailureNotice } from "@/components/FailureNotice";
import { Hash } from "@/components/Hash";
import { KeyNumbers, commitsOf } from "@/components/KeyNumbers";
import { Markdown } from "@/components/Markdown";
import { ResearchNotice } from "@/components/ResearchNotice";
import { apiGet, seg } from "@/lib/api";
import type { Evidence } from "@/lib/types";

export default async function EvidencePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const evidence = await apiGet<Evidence>(`/evidence/${seg(id)}`);
  if (!evidence.ok && evidence.status === 404) notFound();
  if (!evidence.ok) return <FailureNotice failure={evidence} />;
  const item = evidence.data;
  const commits = commitsOf(item.data);
  return (
    <>
      <h1>{item.title}</h1>
      <p className="lead">{item.question}</p>
      <ResearchNotice />
      <section className="card">
        <h2>Where these numbers come from</h2>
        <dl className="facts">
          <dt>Milestone</dt>
          <dd>{item.id}</dd>
          <dt>Write-up</dt>
          <dd>
            docs/results/{item.id}.md, SHA-256 <Hash value={item.markdown_sha256} />
          </dd>
          <dt>Data</dt>
          <dd>
            {item.data_sha256 ? (
              <>
                docs/results/{item.id}.json, SHA-256 <Hash value={item.data_sha256} />
              </>
            ) : (
              "no data file"
            )}
          </dd>
          {commits.map(([key, value]) => (
            <div key={key} className="contents">
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>
                <code>{value}</code>
              </dd>
            </div>
          ))}
        </dl>
      </section>
      <KeyNumbers id={item.id} data={item.data} />
      <section className="card">
        <Markdown text={item.markdown} />
      </section>
    </>
  );
}
