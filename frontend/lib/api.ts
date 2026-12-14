import { cookies } from "next/headers";
import { redirect } from "next/navigation";

import { SESSION_COOKIE, apiBase } from "./session";

/** A failed API call that a page can explain to the user. */
export type Failure = { ok: false; status: number; detail: string };
export type Result<T> = { ok: true; data: T } | Failure;

function detailOf(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
  }
  return `request failed with status ${status}`;
}

/**
 * GET an API path with the caller's own token, on the server.
 *
 * A missing or rejected token sends the user to the login page. Every other
 * failure is returned, so the page can say what went wrong.
 */
export async function apiGet<T>(path: string): Promise<Result<T>> {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!token) redirect("/login");
  let response: Response;
  try {
    response = await fetch(`${apiBase()}${path}`, {
      headers: { Authorization: `Bearer ${token}`, Accept: "application/json" },
      cache: "no-store",
    });
  } catch {
    return { ok: false, status: 503, detail: "the API could not be reached" };
  }
  if (response.status === 401) redirect("/login?expired=1");
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) return { ok: false, status: response.status, detail: detailOf(body, response.status) };
  return { ok: true, data: body as T };
}

/** Encode one path segment for an API URL. */
export function seg(value: string): string {
  return encodeURIComponent(value);
}
