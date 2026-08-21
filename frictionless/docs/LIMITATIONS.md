# Limitations (stated honestly)

## What is REAL in this prototype
- The entire orchestration pipeline: classification routing, taxonomy/network
  mapping, evidence requirement resolution, collection bookkeeping, scoring
  engine, integrity engine, decision engine, burden of proof, constrained
  reasoning, lifecycle state machine, merchant recalculation, analyst overrides,
  feedback loop, audit trail.
- FastAPI + SQLite persistence, SSE streaming, three portals, analytics SQL.
- Deterministic (DEMO) inference is real computation with precomputed/
  hash-derived vision outputs — reproducible and auditable.
- spaCy preprocessing runs if the model is installed; otherwise a regex fallback.

## What is SIMULATED / DEMO
- **Data**: 100% synthetic. No real card members, merchants, transactions, PII.
- **Models**: in this environment torch/transformers are not installed, so
  BART-MNLI, CLIP and BLIP VQA Base run in **DEMO MODE** (clearly labelled). The real
  code paths exist and activate with `AI_MODE=real` when dependencies are present.
- **Evidence collection adapters**: read from the prototype repository rather
  than live carrier/network/merchant APIs.
- **Knowledge graph**: relational integrity signals stand in for Neo4j.
- **Kafka / horizontal scaling**: represented in the production architecture only.
- **Reason-code labels**: simplified demo labels for Amex numeric codes.

## Known functional limitations
- Confidence calibration is heuristic (designed for demo plausibility, not
  production statistics).
- DeterministicClassifier is lexical — paraphrase-heavy descriptions may need
  the real zero-shot model (install transformers) for robust accuracy.
- Document evidence previews are generated SVGs, not OCR'd files.
- Thresholds/weights are tuned on the curated + synthetic corpus; production
  requires per-segment calibration and monitoring.
- Single-file SQLite: concurrent-write heavy workloads need PostgreSQL.
- Image analysis assumes one product per dispute.
- No authentication/RBAC in the prototype (portals are role-simulated).

## What we would never claim
- Real Amex production capability or access to Amex systems.
- Accuracy on real disputes — every figure is mechanism-level on synthetic data.
- That a neural model ran when the UI says DEMO.

## Future production architecture
PostgreSQL + Neo4j + Kafka; fine-tuned classifier on historical disputes;
GPU pool for vision; threshold/weight governance with change control; model
monitoring (drift, fairness dashboards); human-in-the-loop QA sampling;
SOC2/PCI-scoped deployment; network rulebooks as versioned config.
