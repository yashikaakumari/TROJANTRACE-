import type { Metadata } from "next";
import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { ResearchNotice } from "@/components/ResearchNotice";
import { apiGet } from "@/lib/api";
import type { EvidenceEntry } from "@/lib/types";

export const metadata: Metadata = { title: "Evidence" };

export default async function EvidenceIndexPage() {
  const entries = await apiGet<EvidenceEntry[]>("/evidence");
  return (
    <>
      <h1>Evidence</h1>
      <p className="lead">Published results for each research area, one per milestone.</p>
      <ResearchNotice />
      {!entries.ok ? (
        <FailureNotice failure={entries} />
      ) : (
        <div className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Milestone</th>
                <th scope="col">Area</th>
                <th scope="col">Question</th>
              </tr>
            </thead>
            <tbody>
              {entries.data.map((e) => (
                <tr key={e.id}>
                  <td>{e.id}</td>
                  <td>
                    {e.available ? (
                      <Link href={`/evidence/${e.id}`}>{e.title}</Link>
                    ) : (
                      <>
                        {e.title} <span className="label">(not published)</span>
                      </>
                    )}
                  </td>
                  <td>{e.question}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
