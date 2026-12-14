/** Shapes returned by the control-plane API. They mirror backend/src/trojantrace_backend/api.py. */

export interface Me {
  username: string;
  role: string;
  permissions: string[];
}

export interface ModelEntry {
  name: string;
  version_count: number;
  latest_version: string;
  latest_registered_at: string;
}

export interface Version {
  name: string;
  version: string;
  digest: string;
  total_size: number;
  file_count: number;
  registered_seq: number;
  registered_at: string;
}

export interface PassportEvent {
  seq: number;
  event_type: string;
  subject: string;
  payload: unknown;
  recorded_at: string;
  prev_hash: string;
  key_id: string;
  record_hash: string;
  signature: string;
}

export interface Passport {
  version: Version;
  events: PassportEvent[];
}

export interface VerifyReport {
  valid: boolean;
  length: number;
  head_hash: string;
  first_bad_seq: number | null;
  reason: string | null;
}

export interface Comparison {
  same_digest: boolean;
  added: string[];
  removed: string[];
  changed: string[];
  unchanged: number;
}

export interface EvidenceEntry {
  id: string;
  title: string;
  area: string;
  question: string;
  available: boolean;
}

export interface Evidence {
  id: string;
  title: string;
  area: string;
  question: string;
  markdown: string;
  markdown_sha256: string;
  data: unknown;
  data_sha256: string | null;
}
