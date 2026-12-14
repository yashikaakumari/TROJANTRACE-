import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

// Every page gets a fresh CSP nonce, so nothing is prerendered.
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: { default: "TrojanTrace X", template: "%s | TrojanTrace X" },
  description: "Model integrity, backdoor forensics, repair and monitoring evidence.",
  robots: { index: false, follow: false },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
