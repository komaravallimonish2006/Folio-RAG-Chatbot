# Orbit Cloud — Product FAQ & API Limits

## Plans and Pricing
- **Starter (Free)**: Up to 3 projects, 500 MB document storage, 1,000 RAG queries per month, and community support.
- **Pro ($29/month)**: Unlimited projects, 25 GB document storage, 50,000 RAG queries per month, hybrid search + reranking, and email support with 24-hour SLA.
- **Enterprise (Custom)**: Dedicated VPC deployment, SSO/SAML, custom retention policies, 99.95% uptime SLA, and audit logging.

## Supported File Formats
Orbit Cloud supports PDF, Markdown (`.md`), plain text (`.txt`), CSV, and JSON files up to 50 MB each. Scanned PDFs should be OCR-processed before upload for best retrieval quality.

## Rate Limits and Latency
- Starter tier allows 30 requests per minute per API key.
- Pro tier allows 300 requests per minute per API key.
- Typical end-to-end streaming time-to-first-token (TTFT) is under 450 ms when using top-5 retrieval without reranking.

## Data Privacy
Uploaded documents are isolated per workspace and encrypted at rest using AES-256 and in transit using TLS 1.3. Customer documents are never used to train foundation models.
