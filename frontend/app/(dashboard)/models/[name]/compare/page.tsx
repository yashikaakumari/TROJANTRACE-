import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { apiGet, seg } from "@/lib/api";
import type { Comparison } from "@/lib/types";

function List({ title, items }: { title: string; items: string[] }) {
  return (
    <section className="card">
      <h2>
        {title} ({items.length})
      </h2>
      {items.length === 0 ? (
        <p className="label">none</p>
      ) : (
        <ul>
          {items.map((path) => (
            <li key={path}>
              <code>{path}</code>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export default async function ComparePage({
  params,
  searchParams,
}: {
  params: Promise<{ name: string }>;
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const model = decodeURIComponent((await params).name);
  const query = await searchParams;
  const a = typeof query.a === "string" ? query.a : "";
  const b = typeof query.b === "string" ? query.b : "";
  const back = <Link href={`/models/${seg(model)}`}>Back to {model}</Link>;
  if (!a || !b) {
    return (
      <>
        <h1>Compare versions</h1>
        <p className="error">Choose two versions to compare. {back}</p>
      </>
    );
  }
  const diff = await apiGet<Comparison>(`/compare/${seg(model)}/${seg(a)}/${seg(b)}`);
  return (
    <>
      <h1>
        {model}: {a} to {b}
      </h1>
      <p className="lead">File-level difference between the two registered manifests. {back}</p>
      {!diff.ok ? (
        <FailureNotice failure={diff} />
      ) : (
        <>
          <p className={`card ${diff.data.same_digest ? "ok" : "warn"}`} data-testid="compare-verdict">
            {diff.data.same_digest
              ? "Identical digests: the two versions have exactly the same files."
              : `The versions differ. ${diff.data.unchanged} ${diff.data.unchanged === 1 ? "file is" : "files are"} unchanged.`}
          </p>
          <List title="Changed" items={diff.data.changed} />
          <List title="Added" items={diff.data.added} />
          <List title="Removed" items={diff.data.removed} />
        </>
      )}
    </>
  );
}
