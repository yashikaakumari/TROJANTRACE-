import { execFileSync, spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

import { API_URL, DASHBOARD_URL, FRONTEND, REPO, STATE, STATE_FILE, type Stack } from "./stack";

/**
 * A real stack on throwaway state: the API on a new SQLite database serving
 * the repository's published results, and the built dashboard pointing at it.
 */
function passport(args: string[]): string {
  return execFileSync("uv", ["run", "--quiet", "trojantrace-passport", ...args], {
    cwd: REPO,
    encoding: "utf-8",
    stdio: ["ignore", "pipe", "ignore"],
  }).trim();
}

async function waitFor(url: string, init: RequestInit = {}, seconds = 60): Promise<void> {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url, init);
      if (response.status < 500) return;
    } catch {
      // not up yet
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`${url} did not come up in ${seconds} s`);
}

function modelDir(version: string, files: Record<string, string>): string {
  const directory = path.join(STATE, "models", version);
  mkdirSync(directory, { recursive: true });
  for (const [name, content] of Object.entries(files)) writeFileSync(path.join(directory, name), content);
  return directory;
}

const started: number[] = [];

function stopStarted(): void {
  for (const pid of started) {
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      // already gone
    }
  }
}

export default async function globalSetup(): Promise<void> {
  try {
    await start();
  } catch (error) {
    stopStarted();
    throw error;
  }
}

async function start(): Promise<void> {
  rmSync(STATE, { recursive: true, force: true });
  mkdirSync(STATE, { recursive: true });
  const db = path.join(STATE, "passport.db");
  const key = path.join(STATE, "signing.key");
  passport(["keygen", "--out", key]);
  passport(["migrate", "--db", db]);
  const token = (name: string, role: string) => passport(["user", "add", "--db", db, "--name", name, "--role", role]).split("\n")[0] ?? "";
  const tokens = { admin: token("admin", "admin"), viewer: token("viewer", "viewer"), worker: token("bot", "worker") };

  const api = spawn(
    "uv",
    [
      "run", "--quiet", "trojantrace-passport", "serve",
      "--db", db, "--key", key, "--quarantine", path.join(STATE, "quarantine"),
      "--port", new URL(API_URL).port, "--rate-burst", "1000", "--rate-per-second", "200",
      "--evidence-dir", path.join(REPO, "docs", "results"),
    ],
    { cwd: REPO, detached: true, stdio: "ignore" },
  );
  started.push(api.pid ?? 0);
  const auth = { headers: { Authorization: `Bearer ${tokens.admin}` } };
  await waitFor(`${API_URL}/me`, auth);

  const name = "demo-lora";
  const versions = { "1.0": { "config.json": '{"r": 8}\n', "adapter.safetensors": "weights-v1" },
    "1.1": { "config.json": '{"r": 8}\n', "adapter.safetensors": "weights-v2", "README.md": "notes\n" } };
  const digests: Record<string, string> = {};
  for (const [version, files] of Object.entries(versions)) {
    const manifest = passport(["hash", modelDir(version, files), "--name", name, "--version", version, "--source", "e2e fixture"]);
    const response = await fetch(`${API_URL}/models`, {
      method: "POST",
      headers: { ...auth.headers, "Content-Type": "application/json" },
      body: manifest,
    });
    if (response.status !== 201) throw new Error(`registering ${version} failed: ${await response.text()}`);
    digests[version] = (JSON.parse(manifest) as { digest: string }).digest;
  }
  await fetch(`${API_URL}/passport/${name}/1.1/events`, {
    method: "POST",
    headers: { ...auth.headers, "Content-Type": "application/json" },
    body: JSON.stringify({ event_type: "note", payload: { text: "reviewed by e2e" } }),
  });

  const dashboard = spawn("npx", ["next", "start", "-p", new URL(DASHBOARD_URL).port, "--hostname", "127.0.0.1"], {
    cwd: FRONTEND,
    detached: true,
    stdio: "ignore",
    env: { ...process.env, TT_API_URL: API_URL, NEXT_TELEMETRY_DISABLED: "1" },
  });
  started.push(dashboard.pid ?? 0);
  await waitFor(`${DASHBOARD_URL}/login`);

  const stack: Stack = {
    pids: started,
    tokens,
    model: { name, versions: Object.keys(versions), digests },
  };
  writeFileSync(STATE_FILE, JSON.stringify(stack, null, 2));
}
