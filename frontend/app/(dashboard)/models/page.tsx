import type { Metadata } from "next";
import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { apiGet, seg } from "@/lib/api";
import type { ModelEntry } from "@/lib/types";

export const metadata: Metadata = { title: "Registry" };

export default async function RegistryPage() {
  const models = await apiGet<ModelEntry[]>("/models");
  return (
    <>
      <h1>Model registry</h1>
      <p className="lead">Every model registered in the passport, with its latest version.</p>
      {!models.ok ? (
        <FailureNotice failure={models} />
      ) : models.data.length === 0 ? (
        <p className="card">No model is registered yet. Register one with the API (POST /models).</p>
      ) : (
        <div className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Versions</th>
                <th scope="col">Latest version</th>
                <th scope="col">Registered</th>
              </tr>
            </thead>
            <tbody>
              {models.data.map((m) => (
                <tr key={m.name}>
                  <td>
                    <Link href={`/models/${seg(m.name)}`}>{m.name}</Link>
                  </td>
                  <td>{m.version_count}</td>
                  <td>{m.latest_version}</td>
                  <td>{m.latest_registered_at}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
