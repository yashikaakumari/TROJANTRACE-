import Link from "next/link";
import type { ReactNode } from "react";

import { apiGet } from "@/lib/api";
import type { EvidenceEntry, Me } from "@/lib/types";

export default async function DashboardLayout({ children }: { children: ReactNode }) {
  const me = await apiGet<Me>("/me");
  const evidence = await apiGet<EvidenceEntry[]>("/evidence");
  const entries = evidence.ok ? evidence.data.filter((e) => e.available) : [];
  return (
    <div className="shell">
      <a className="skip" href="#content">
        Skip to content
      </a>
      <aside className="sidebar">
        <h1>TrojanTrace X</h1>
        <div className="who">
          {me.ok ? (
            <>
              {me.data.username} · <span data-testid="role">{me.data.role}</span>
            </>
          ) : (
            "unknown user"
          )}
        </div>
        <nav aria-label="Main">
          <Link href="/">Overview</Link>
          <h2>Model Health Passport</h2>
          <Link href="/models">Registry</Link>
          <Link href="/integrity">Log integrity</Link>
          <h2>Evidence</h2>
          <Link href="/evidence">All results</Link>
          {entries.map((e) => (
            <Link key={e.id} href={`/evidence/${e.id}`}>
              {e.title}
            </Link>
          ))}
        </nav>
        <form method="post" action="/logout">
          <button type="submit" className="secondary">
            Sign out
          </button>
        </form>
      </aside>
      <main id="content">{children}</main>
    </div>
  );
}
