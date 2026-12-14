import type { NextRequest } from "next/server";

/**
 * True when a state-changing request comes from this site's own pages.
 *
 * Browsers send Origin on form posts; a request from another site, or with
 * no Origin at all, is refused.
 */
export function sameOrigin(request: NextRequest): boolean {
  const origin = request.headers.get("origin");
  const host = request.headers.get("host");
  if (!origin || !host) return false;
  try {
    return new URL(origin).host === host;
  } catch {
    return false;
  }
}

/**
 * A redirect to a path on this site, as a 303 so the browser follows with GET.
 *
 * The Location is relative: behind a proxy, or when the server binds to a
 * different name than the browser used, an absolute URL built from
 * request.url can point at another origin, which `form-action 'self'` blocks.
 */
export function seeOther(path: string): Response {
  if (!path.startsWith("/") || path.startsWith("//")) throw new Error("redirects stay on this site");
  return new Response(null, { status: 303, headers: { Location: path } });
}
