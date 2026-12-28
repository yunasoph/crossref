import http from "k6/http";
import { check, sleep } from "k6";

const BASE_URL = (__ENV.BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

const SAMPLES = [
  { slug: "raft-consensus-talk", query: "randomized election timeout RequestVote" },
  { slug: "flash-attention-io-paper", query: "Theorem 1 SRAM HBM IO complexity" },
  { slug: "distributed-token-bucket-repo", query: "ConsistentHashRing locate_shard token bucket" },
  { slug: "distributed-token-bucket-repo", query: "try_acquire check_quota rate_limiter.py" },
];

export const options = {
  vus: 50,
  duration: "30s",
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<220"],
  },
};

export default function () {
  const sample = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
  const res = http.post(
    `${BASE_URL}/api/v1/workspaces/${sample.slug}/search`,
    JSON.stringify({
      query: sample.query,
      mode: "hybrid_rrf_rerank",
      scope: "all",
      top_k: 10,
      include_xray: true,
    }),
    { headers: { "Content-Type": "application/json" } },
  );
  check(res, {
    "status 200": (r) => r.status === 200,
    "has telemetry": (r) => Boolean(r.json("telemetry.total_ms")),
  });
  sleep(0.1);
}
