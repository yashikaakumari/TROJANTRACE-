/** Name of the httpOnly cookie that holds the caller's API token. */
export const SESSION_COOKIE = "tt_session";

/** How long a dashboard session lasts, in seconds. */
export const SESSION_SECONDS = 8 * 60 * 60;

/** Base URL of the control-plane API, read on the server only. */
export function apiBase(): string {
  return (process.env.TT_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
}
