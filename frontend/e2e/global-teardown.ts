import { readFileSync } from "node:fs";

import { STATE_FILE, type Stack } from "./stack";

export default async function globalTeardown(): Promise<void> {
  let stack: Stack;
  try {
    stack = JSON.parse(readFileSync(STATE_FILE, "utf-8")) as Stack;
  } catch {
    return;
  }
  for (const pid of stack.pids) {
    if (!pid) continue;
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      // already gone
    }
  }
}
