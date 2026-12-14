import Link from "next/link";

import { FailureNotice } from "@/components/FailureNotice";
import { Hash } from "@/components/Hash";
import { apiGet, seg } from "@/lib/api";
import { bytes } from "@/lib/format";
import type { Version } from "@/lib/types";

export default async function ModelPage({ params }: { params: Promise<{ name: string }> }) {
  const { name } = await params;
  const model = decodeURIComponent(name);
  const versions = await apiGet<Version[]>(`/models/${seg(model)}/versions`);
  return (
    <>
      <h1>{model}</h1>
      <p className="lead">Registered versions, oldest first.</p>
      {!versions.ok ? (
        <FailureNotice failure={versions} />
      ) : (
        <>
          <div className="card table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Version</th>
                  <th scope="col">Digest</th>
                  <th scope="col">Files</th>
                  <th scope="col">Size</th>
                  <th scope="col">Registered</th>
                </tr>
              </thead>
              <tbody>
                {versions.data.map((v) => (
                  <tr key={v.version}>
                    <td>
                      <Link href={`/models/${seg(model)}/versions/${seg(v.version)}`}>{v.version}</Link>
                    </td>
                    <td>
                      <Hash value={v.digest} />
                    </td>
                    <td>{v.file_count}</td>
                    <td>{bytes(v.total_size)}</td>
                    <td>{v.registered_at}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {versions.data.length > 1 ? (
            <form className="card" method="get" action={`/models/${seg(model)}/compare`}>
              <h2>Compare two versions</h2>
              <label htmlFor="a">From</label>
              <select id="a" name="a" defaultValue={versions.data.at(-2)?.version}>
                {versions.data.map((v) => (
                  <option key={v.version}>{v.version}</option>
                ))}
              </select>
              <label htmlFor="b">To</label>
              <select id="b" name="b" defaultValue={versions.data.at(-1)?.version}>
                {versions.data.map((v) => (
                  <option key={v.version}>{v.version}</option>
                ))}
              </select>{" "}
              <button type="submit">Compare</button>
            </form>
          ) : null}
        </>
      )}
    </>
  );
}
