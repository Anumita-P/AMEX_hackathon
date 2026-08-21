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

## Grounding data: provenance, licences and reach

Stage B damage assessment can be *grounded* - fine-tuned on real photographs of
damaged products - rather than answering from generic pretraining. What that
does and does not entitle us to say:

**The images are real.** Every training image is a real photograph with a human
label. Nothing is AI-generated. Only the question/answer *text* is templated
from each image's existing label (an image labelled `crack` becomes "is this
item damaged?" -> "yes"), which is the standard way to build VQA supervision
from a labelled classification dataset.

**Sources and licences** (downloaded by `download_grounding_data.py`; see
`dataset_grounding/MANIFEST.json` for the exact counts of whatever was fetched):

| Source | Content | Licence | Obligation |
|---|---|---|---|
| Mobile Damage Diagnosis (Roboflow/AbhinavPOC, HF mirror `harshdadiya-wappnet/mobile_damage_diagnosis`) | real phone & laptop screen photos: crack / scratch / dead pixel / line defect | **Apache-2.0** | attribution |
| Laptop Screen Damage Detection (Roboflow Universe, AANISH USMAN) | real laptop-screen photographs: crack / lines / fade / spot, plus intact `Normal` | **CC BY 4.0** | attribution |
| MVTec AD — `wood`, `transistor` (HF mirror `Voxel51/mvtec-ad`) | real industrial photographs; intact (`good`) and defect images | **CC BY-NC-SA 4.0** | **NON-COMMERCIAL research use only**; attribution; share-alike |

The MVTec licence is non-commercial. That is acceptable for a hackathon
prototype and is recorded here deliberately: **this grounding corpus could not
be used in a commercial deployment as-is.** A production system would need
licensed or first-party damage imagery.

**Where the grounded model generalises, and where it does not.** The training
distribution is phone screens, **laptop screens**, timber surfaces and small
electronic components. The laptop source matters specifically because the
flagship demo case is a cracked laptop: without it the corpus would be
handheld devices only, and a laptop open on a desk is a different framing,
scale and lighting regime from a phone held at arm's length. It should be expected to transfer reasonably to those, and *not* to
be trusted on categories it has never seen - upholstered furniture, glassware,
food, textiles, vehicles. We do not claim furniture coverage beyond wood
surfaces; broader furniture imagery would have to be added before we did.

The Roboflow laptop source requires an API key to export, so it is opt-in in
`download_grounding_data.py`: the export is cached under
`dataset_grounding/.sources/` and reused, and the corpus builds without it
(phones and tablets only) if no key is available. The key is read from
`ROBOFLOW_API_KEY` and is never written to disk.

**Grounded is not infallible, and grounded never decides.** Fine-tuning raises
the *strength of one evidence item* by 0.05 (`scoring.GROUNDED_STRENGTH_UPLIFT`)
and nothing else. The rule engine still makes the decision, so "ML for
understanding, rules for deciding" remains true after grounding.

**If grounding did not happen, the system says so.** With no fine-tuned
checkpoint the adapter runs zero-shot and reports provenance `ZERO_SHOT`; with
no calibrated head it reports `GROUNDED_VQA` rather than `GROUNDED_CALIBRATED`;
in DEMO mode it reports `DEMO`. The UI reads that field rather than inferring
grounding from a model name.

## Retrieval (RAG) limitations

- The rule corpus is **synthetic**. Every entry in
  `data/rules_corpus/network_rules.json` is labelled `[SYNTHETIC DEMO RULE]`
  and is *modelled on* published chargeback guidance, not copied from an actual
  Amex rulebook. Citations demonstrate the mechanism; they are not legal
  authority.
- Retrieval only ever **adds supporting references**. The governing rule is
  chosen deterministically from configuration by `reasoning.rule_citation()`.
  An embedding cannot change which rule governs a dispute.
- Eligibility (network + dispute type) is a **hard config filter applied before**
  the dense rerank, so a semantically similar but inapplicable rule cannot
  surface.
- Retrieval is **optional**. Without the FAISS index the explanation keeps its
  deterministic citation and simply carries no retrieved supporting rules;
  `system_info.retrieval_backend.available` reports `false` with the reason.
- No model generates explanation text. Retrieval fetches stored rule text,
  templates state the facts, citations bind the two.

## What we would never claim
- Real Amex production capability or access to Amex systems.
- Accuracy on real disputes — every figure is mechanism-level on synthetic data.
- That a neural model ran when the UI says DEMO.

## Future production architecture
PostgreSQL + Neo4j + Kafka; fine-tuned classifier on historical disputes;
GPU pool for vision; threshold/weight governance with change control; model
monitoring (drift, fairness dashboards); human-in-the-loop QA sampling;
SOC2/PCI-scoped deployment; network rulebooks as versioned config.
