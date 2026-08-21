# Frictionless — Security, Privacy & Threat Model (Part 3)

Covers: role-based access & data isolation (Sec. 12), PII/privacy (Sec. 13),
encryption & secure evidence (Sec. 14), threat model (Sec. 25).
Everything below describes the **implemented MVP** unless tagged **[FUTURE]** /
**[PRODUCTION RECOMMENDATION]**. See also `docs/LIMITATIONS.md`.

---

## Section 12 — Role-Based Access & Data Isolation

### 12.1 Model

Three roles with server-side scoping. The single source of truth is
`backend/app/services/access.py`:

* `resolve_actor(...)` — FastAPI dependency. Identity comes from an **authenticated
  session token** (HMAC-signed, issued by `POST /api/auth/login`), read from the
  `Authorization: Bearer` header — or the `access_token` query param where headers are
  unavailable (EventSource streams / report downloads). The legacy query-param identity
  is honoured only when `AUTH_ALLOW_QUERY_ROLES=1` (test/offline tooling); it is **OFF**
  in the shipped app, so an unauthenticated caller cannot pick a role from the URL.
* `scope_clauses(actor, alias)` — returns the SQL WHERE fragment for list/report queries.
* `ensure_can_view(dispute, actor)` — ownership check on a single object.
* `ensure_analyst(actor)` — 403 for analyst-only endpoints.

> **SECURITY** — Ownership failures return a **uniform 404** (`"case not found"`), not 403,
> so an attacker cannot probe whether another party's dispute exists (anti-enumeration).

```mermaid
flowchart TD
    REQ[Request with role + id params] --> RA[resolve_actor]
    RA -->|analyst| ALL[no SQL restriction]
    RA -->|merchant| M[WHERE d.merchant_id = ?]
    RA -->|card_member| C[WHERE d.card_member_id = ?]
    M --> Q[Scoped SQL query]
    C --> Q
    ALL --> Q
    Q --> P[PII projection]
    OBJ[Single-object access] --> OC[ensure_can_view]
    OC -->|not owner| X[404 — no existence leak]
```
*Figure 3.1 — Role scoping and ownership enforcement.*

### 12.2 Role-access matrix (implemented only)

| Feature | Analyst | Merchant | Card Member |
|---|---|---|---|
| Global dashboard/analytics | ✅ | ❌ | ❌ |
| List all disputes | ✅ | own only | own only |
| Case detail | ✅ | own only | own only |
| Evidence view | ✅ | own only | own (summary) |
| Encrypted receipt upload | — | own cases | — |
| Encrypted download | own scope | own only | own only |
| Merchant response | (demo allowed) | own only | ❌ |
| Override / counterfactual / feedback | ✅ | ❌ (403) | ❌ (403) |
| Reports (summary + CSV) | global | own only | own only |
| Identity directory | ✅ | ✅ (selector) | ✅ (selector) |

Enforcement points (verified by `tests/test_security.py`):
* `GET /api/cases` — `scope_clauses` in `store.list_cases`.
* `GET /api/cases/{id}`, `/api/evidence/{id}`, `/api/evidence/{id}/download`,
  `/api/cases/{id}/audit` — `ensure_can_view`.
* `POST /api/cases/{id}/merchant-response` — `ensure_can_view`.
* `POST /api/cases/{id}/analyst-action`, `/counterfactual`, `GET /api/feedback` — `ensure_analyst`.
* `GET /api/reports/*` — `scope_clauses` (server-side; never client-filtered).

---

## Section 13 — PII / Privacy

### 13.1 What PII exists
Synthetic only: `card_members.name`, `email_masked`, `city`; transaction cities. **No phone
numbers and no street addresses exist in the schema** (nothing to leak).

### 13.2 Masking helpers (`services/pii.py`)

```python
mask_name("Rahul Sharma") -> "R•••• S•••••"
mask_email("ra•••@example.com") -> "r***@example.com"
mask_phone("+91 98765 43210") -> "******3210"
```

### 13.3 Role-specific projection (`project_card_member`, `project_list_row`)
* **Merchant viewing a case**: member name masked, email re-masked, `city` removed.
* **Merchant list rows**: `customer_name` masked.
* **CSV exports**: customer names masked for **every** role.
* **Card member**: sees own record (own-name visibility is expected).
* **Analyst**: full records in-app (operational need); exports still masked.

### 13.4 Logging considerations
Audit rows carry amounts/statuses/actions, not contact details. Merchant statements are
business content (truncated to 120 chars in audit), not PII fields.

### 13.5 Implemented vs recommended

| Item | Status |
|---|---|
| Masked email in DB; masking on projection; no phone/address | [IMPLEMENTED] |
| Uniform 404 anti-enumeration | [IMPLEMENTED] |
| Field-level encryption of PII columns | [FUTURE] |
| Data retention / deletion workflows | [PRODUCTION RECOMMENDATION] |

---

## Section 14 — Encryption & Secure Evidence

### 14.1 Mechanism
`services/crypto.py` uses **Fernet** (AES-128-CBC + HMAC-SHA256, authenticated encryption).
Key source: env var `EVIDENCE_ENCRYPTION_KEY`, optionally loaded from a git-ignored `.env`
(`config._load_dotenv`; real env vars win). The key is **never hard-coded** and `.env.example`
contains no secret.

### 14.2 Upload flow (`POST /api/evidence/upload`)
1. Ownership validated (`ensure_can_view`).
2. If `EVIDENCE_ENCRYPTION_KEY` unset → **503** (refuses to store plaintext; never pretends).
3. Base64 body decoded (400 if invalid/empty).
4. `Fernet.encrypt` → written to `data/secure_evidence/{evidence_id}.enc` (git-ignored).
5. Evidence row inserted with `kind='upload'`, `asset_path=NULL`,
   `data_json={stored:"encrypted-at-rest", algorithm, original_filename, size_bytes}`.
6. Audit event `evidence_uploaded_encrypted`.

### 14.3 Download flow (`GET /api/evidence/{id}/download`)
Ownership validated → blob read → `Fernet.decrypt` → streamed with
`Content-Disposition` using the original filename. Non-upload kinds → 404.
Demo static assets (`/assets/...`) are **not** served through this endpoint and remain
clearly separate, unencrypted demo material.

```mermaid
flowchart TD
    M[Merchant] --> U[Upload receipt base64]
    U --> A[Authorization: ensure_can_view]
    A -->|not owner| X[404]
    A --> K{Key configured?}
    K -->|no| E503[503 — refuses plaintext]
    K -->|yes| ENC[Fernet encrypt]
    ENC --> ST[(data/secure_evidence/*.enc)]
    D[Download request] --> A2[Ownership validation]
    A2 --> DEC[Fernet decrypt] --> DL[Stream original bytes]
```
*Figure 3.2 — Encrypted upload/download flow.*

> **MVP NOTE** — This is encryption-at-rest with a single local key.
> **PRODUCTION NOTE** — use a managed KMS/HSM with envelope encryption, per-tenant data keys,
> key rotation and access logging; store objects in S3 with bucket policies.

---

## Section 25 — Security Threat Model (MVP)

| # | Threat | Attack surface | Current mitigation | Remaining limitation | Production recommendation |
|---|---|---|---|---|---|
| 1 | Unauthorized dispute access (BOLA/IDOR) | `GET /api/cases/{id}` | `ensure_can_view` → uniform 404 | — | JWT + server-side claims |
| 2 | Cross-merchant data access | list/report endpoints | `scope_clauses` SQL filter + login token | prototype credential store (fixed demo accounts) | external IdP + per-user credentials |
| 3 | Manipulated IDs in URLs | all object endpoints | ownership checks everywhere | — | keep + automated IDOR tests |
| 4 | PII leakage in responses | bundles/exports | masking + projection | analyst sees names in-app | field-level ACLs |
| 5 | Unencrypted evidence at rest | uploads | Fernet + 503-if-no-key | single local key, no rotation | KMS envelope encryption |
| 6 | Unauthorized file download | download endpoint | ownership before decrypt | — | signed URLs + audit |
| 7 | API misuse / abuse | all endpoints | none (no rate limiting) | open CORS `*` for dev | rate limits, locked CORS |
| 8 | Sensitive info in logs | audit trail | no PII fields stored | statements truncated only | log DLP scanning |
| 9 | Model-supply-chain risk | real-model downloads | DEMO default; models optional | HF downloads unverified | pinned hashes, private registry |

> **SECURITY** — This is an MVP. It passes IDOR/PII/encryption tests but is **not** a
> production security posture: no authentication strength, no rate limiting, open CORS.
