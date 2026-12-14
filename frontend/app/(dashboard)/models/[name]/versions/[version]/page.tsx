import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { Hash } from "@/components/Hash";
import { apiGet, seg } from "@/lib/api";
import { bytes } from "@/lib/format";
import type { Passport } from "@/lib/types";

interface RegisteredFile {
  path: string;
  sha256: string;
  size: number;
}

function filesOf(payload: unknown): RegisteredFile[] {
  if (!payload || typeof payload !== "object" || !("files" in payload)) return [];
  const files = (payload as { files: unknown }).files;
  return Array.isArray(files) ? (files as RegisteredFile[]) : [];
}

function sourceOf(payload: unknown): string | null {
  if (payload && typeof payload === "object" && "source" in payload) {
    const source = (payload as { source: unknown }).source;
    return typeof source === "string" ? source : null;
  }
  return null;
}

export default async function PassportPage({
  params,
}: {
  params: Promise<{ name: string; version: string }>;
}) {
  const raw = await params;
  const name = decodeURIComponent(raw.name);
  const version = decodeURIComponent(raw.version);
  const passport = await apiGet<Passport>(`/passport/${seg(name)}/${seg(version)}`);
  if (!passport.ok) {
    return (
      <>
        <h1>
          {name} {version}
        </h1>
        <FailureNotice failure={passport} />
      </>
    );
  }
  const { version: summary, events } = passport.data;
  const registration = events.find((e) => e.event_type === "model_version_registered");
  const files = filesOf(registration?.payload);
  return (
    <>
      <h1>
        {name} {version}
      </h1>
      <p className="lead">
        Model Health Passport. <Link href={`/models/${seg(name)}`}>All versions of {name}</Link>
      </p>
      <section className="card">
        <h2>Registration</h2>
        <dl className="facts">
          <dt>Digest</dt>
          <dd>
            <code data-testid="digest">{summary.digest}</code>
          </dd>
          <dt>Source</dt>
          <dd>{sourceOf(registration?.payload) ?? "not recorded"}</dd>
          <dt>Files</dt>
          <dd>
            {summary.file_count} ({bytes(summary.total_size)})
          </dd>
          <dt>Registered</dt>
          <dd>
            {summary.registered_at} (record {summary.registered_seq})
          </dd>
        </dl>
      </section>
      <section className="card table-wrap">
        <h2>Files</h2>
        <table>
          <thead>
            <tr>
              <th scope="col">Path</th>
              <th scope="col">SHA-256</th>
              <th scope="col">Size</th>
            </tr>
          </thead>
          <tbody>
            {files.map((f) => (
              <tr key={f.path}>
                <td>
                  <code>{f.path}</code>
                </td>
                <td>
                  <Hash value={f.sha256} />
                </td>
                <td>{bytes(f.size)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="card">
        <h2>History ({events.length} signed records)</h2>
        <ol data-testid="events">
          {events.map((e) => (
            <li key={e.seq}>
              <strong>{e.event_type}</strong> · record {e.seq} · {e.recorded_at} · hash{" "}
              <Hash value={e.record_hash} /> · key <code>{e.key_id}</code>
              {e.event_type !== "model_version_registered" ? (
                <pre>{JSON.stringify(e.payload, null, 2)}</pre>
              ) : null}
            </li>
          ))}
        </ol>
      </section>
    </>
  );
}
