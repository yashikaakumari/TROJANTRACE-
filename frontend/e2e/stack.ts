import path from "node:path";

/** Paths and ports shared by the end-to-end setup, teardown and tests. */
export const FRONTEND = path.resolve(__dirname, "..");
export const REPO = path.resolve(FRONTEND, "..");
export const STATE = path.join(__dirname, ".state");
export const STATE_FILE = path.join(STATE, "stack.json");
export const API_URL = "http://127.0.0.1:8765";
export const DASHBOARD_URL = "http://127.0.0.1:3100";

export interface Stack {
  pids: number[];
  tokens: { admin: string; viewer: string; worker: string };
  model: { name: string; versions: string[]; digests: Record<string, string> };
}
