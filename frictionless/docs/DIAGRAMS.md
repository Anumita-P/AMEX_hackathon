# Frictionless — Diagram Collection (Part 7)

All diagrams correspond to implemented components (verified against `backend/app` and
`frontend/src`). Diagrams also appear inline in Parts 1–6; this file is the consolidated set.

## D1 — System architecture
```mermaid
flowchart TD
    FE[React SPA] --> API[FastAPI routers]
    API --> AC[access.py Actor]
    AC --> ST[store.py]
    AC --> RP[reports.py]
    AC --> EV[evidence router]
    ST --> DB[(SQLite)]
    API --> PL[pipeline.py SSE]
    PL --> EN[engines: classify/map/collect/score/integrity/decide/explain]
    EN --> MD[model adapters REAL/DEMO]
    EV --> CR[crypto.py] --> FS[(secure_evidence/*.enc)]
    ST --> AU[audit.py] --> DB
```

## D2 — AI model pipeline (independent per-stage fallback)
```mermaid
flowchart TD
    T[description] --> BQ{BART loads?}
    BQ -->|yes| BR[BART-large-MNLI · REAL]
    BQ -->|no| BD[DeterministicClassifier · DEMO]
    BR --> CLS[classification + confidence]
    BD --> CLS
    I[image evidence] --> AQ{CLIP loads?}
    AQ -->|yes| AR[CLIP ViT-L/14 · REAL · Stage A]
    AQ -->|no| AD[MockVisionModel · DEMO · Stage A]
    I --> BQ2{BLIP VQA Base loads?}
    BQ2 -->|yes| BR2[BLIP VQA Base · REAL · Stage B]
    BQ2 -->|no| BD2[MockDamage · DEMO · Stage B]
    AR --> VA[verification]
    AD --> VA
    BR2 --> DA[damage assessment]
    BD2 --> DA
    VA --> EA[evidence analysis]
    DA --> EA
    EA --> DEC[decision engine]
```
*CLIP (Stage A) and BLIP VQA Base (Stage B) load independently — a VQA failure never disables
CLIP. Tested RTX 3050 Ti (4 GB): BART REAL, CLIP REAL, BLIP VQA Base REAL (blip-vqa-base replaced
the too-large BLIP-2 OPT-2.7B).*

## D2b — Per-model load / fallback
```mermaid
flowchart TD
    M{Model available\nand loads?} -->|yes| R[REAL]
    M -->|no| D[DEMO fallback]
```

## D3 — Evidence lifecycle
```mermaid
flowchart TD
    TY[internal type] --> RQ[required evidence rules.yaml]
    RQ --> CO[collect vs repository]
    CO --> VE[verification flags]
    VE --> SC[scoring: strength/band]
    SC --> DE[decision contributions]
    UP[upload] --> EN[Fernet encrypt] --> ST[(.enc store)]
    ST --> DL[authorized decrypt]
```

## D4 — Decision engine
```mermaid
flowchart TD
    S[scored evidence] --> DIM[per-category dimension signals -1..+1]
    DIM --> W[weights × signals] --> SC[score -1..+1]
    SC --> MC{missing critical?}
    MC -->|yes| RME[REQUEST_MORE_EVIDENCE / ESCALATE]
    MC -->|no| TH[threshold bands]
    TH --> FL{integrity flag?}
    FL -->|yes| ES[ESCALATE never deny]
    FL -->|no| ACT[AUTO_APPROVE / RME / ESCALATE / REPRESENT / AUTO_DENY]
    ACT --> CF[confidence model] --> OUT[action + refund]
```

## D5 — Role-based access
```mermaid
flowchart TD
    R[request role+id] --> A[resolve_actor]
    A -->|analyst| ALL[full access]
    A -->|merchant| MS[SQL merchant_id = ?]
    A -->|card_member| CS[SQL card_member_id = ?]
    MS --> O[ensure_can_view per object]
    CS --> O
    O -->|not owner| X[404 uniform]
```

## D6 — Encryption flow
```mermaid
flowchart TD
    U[upload base64] --> AU[authz] --> K{key?}
    K -->|no| E[503]
    K -->|yes| F[encrypt] --> S[(.enc)]
    D[download] --> AU2[authz] --> G[decrypt] --> R[stream]
```

## D7 — Database ER (implemented tables)
```mermaid
erDiagram
    card_members ||--o{ disputes : files
    merchants ||--o{ disputes : disputed
    transactions ||--o| disputes : triggers
    disputes ||--o{ evidence : has
    disputes ||--o{ decisions : results
    disputes ||--o{ merchant_responses : receives
    disputes ||--o{ analyst_actions : overridden
    disputes ||--o{ feedback : trains
    disputes ||--o{ refunds : refunds
    disputes ||--o{ audit_events : audited
```

## D8 — State machine
```mermaid
stateDiagram-v2
    [*] --> FILED
    [*] --> MERCHANT_WINDOW
    FILED --> CLASSIFIED
    MERCHANT_WINDOW --> CLASSIFIED
    CLASSIFIED --> EVIDENCE_GATHERED
    EVIDENCE_GATHERED --> DECIDED
    EVIDENCE_GATHERED --> REQUESTED_EVIDENCE
    EVIDENCE_GATHERED --> ESCALATED
    REQUESTED_EVIDENCE --> DECIDED
    REQUESTED_EVIDENCE --> ESCALATED
    REQUESTED_EVIDENCE --> RESOLVED
    ESCALATED --> RESOLVED
    DECIDED --> RESOLVED
```

## D9–D16 — Sequence diagrams

### D9 Create/load a dispute
```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend
    participant API as FastAPI
    participant DB as SQLite
    U->>FE: open /api-driven page
    FE->>API: GET /api/cases?role=… (+identity)
    API->>API: resolve_actor → scope_clauses
    API->>DB: scoped SELECT
    DB-->>API: rows
    API-->>FE: projected cases
```

### D10 Run AI resolution
```mermaid
sequenceDiagram
    participant FE
    participant API
    participant PL as pipeline.py
    participant EN as engines
    participant DB
    FE->>API: GET /api/cases/{id}/resolve/stream
    API->>PL: stream_events
    loop 10 stages
        PL->>EN: run stage
        EN-->>PL: result
        PL->>DB: persist + audit
        PL-->>FE: SSE stage event
    end
    PL-->>FE: complete {action,score,confidence,refund}
```

### D11 Merchant submits evidence
```mermaid
sequenceDiagram
    participant M as Merchant UI
    participant API
    participant AC as actions.py
    participant DB
    M->>API: POST merchant-response (role=merchant)
    API->>AC: ensure_can_view → merchant_response
    AC->>DB: insert response + evidence
    AC->>AC: recalculate (score→decision)
    AC->>DB: update dispute + decisions + audit
    AC-->>M: recalculation result
```

### D12 Card member views a dispute
```mermaid
sequenceDiagram
    participant C as Card Member UI
    participant API
    participant DB
    C->>API: GET /api/cases/{id} (role=card_member)
    API->>API: ensure_can_view
    alt not owner
        API-->>C: 404
    else owner
        API->>DB: bundle
        API-->>C: projected bundle (plain-language fields)
    end
```

### D13 Analyst reviews a case
```mermaid
sequenceDiagram
    participant A as Analyst UI
    participant API
    participant DB
    A->>API: GET case + audit (role=analyst)
    API-->>A: full bundle
    A->>API: POST counterfactual
    API-->>A: invariant=true
    A->>API: POST analyst-action (reason)
    API->>DB: analyst_actions + feedback + audit
    API-->>A: final_action
```

### D14 Report generation
```mermaid
sequenceDiagram
    participant U as Any role UI
    participant API as reports.py
    participant DB
    U->>API: GET /api/reports/disputes.csv?role=…
    API->>API: scope_clauses(actor)
    API->>DB: scoped SELECT
    DB-->>API: rows
    API-->>U: CSV (customer names masked)
```

### D15 Encrypted evidence upload/download
```mermaid
sequenceDiagram
    participant M as Merchant UI
    participant API as evidence router
    participant CR as crypto.py
    participant FS as secure_evidence/
    M->>API: POST upload (base64)
    API->>API: ensure_can_view
    API->>CR: encrypt_bytes
    CR->>FS: write .enc
    API->>FS: (row asset_path=NULL, kind=upload)
    API-->>M: {stored:"encrypted-at-rest"}
    M->>API: GET download
    API->>API: ensure_can_view
    API->>CR: decrypt_bytes
    CR-->>API: plaintext
    API-->>M: octet-stream
```

### D16 Role-scoped API request (generic)
```mermaid
sequenceDiagram
    participant FE
    participant API
    participant AC as access.py
    FE->>API: request + role/merchant_id/card_member_id
    API->>AC: resolve_actor
    alt invalid
        AC-->>API: 400
    end
    API->>AC: scope_clauses / ensure_can_view / ensure_analyst
    alt denied
        AC-->>API: 404/403
    end
    API-->>FE: scoped response
```
