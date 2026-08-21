# Taxonomy Validation Report

Generated: 2026-08-18T15:36:42Z  
Source files: `configuration/taxonomy.yaml` (technical taxonomy, 36 types) vs `configuration/network_mapping.yaml` (supplied mapping, treated as **authoritative** for network-code mapping).

**Policy:** discrepancies are reported and preserved, never silently fixed.

## Counts
- Technical taxonomy codes: **36**
- Supplied mapping rows: **37**
- Common codes: **34**
- Technical-only codes (no supplied mapping): **2**
- Mapping-only codes (not in taxonomy): **3**

## Common codes
`AR-01`, `AR-02`, `AR-03`, `AR-04`, `AR-05`, `BA-01`, `BA-02`, `BA-03`, `BA-04`, `BA-05`, `BA-06`, `BA-07`, `FR-01`, `FR-02`, `FR-03`, `FR-05`, `FR-06`, `NR-01`, `NR-02`, `NR-03`, `NR-04`, `NR-05`, `QD-01`, `QD-02`, `QD-03`, `QD-04`, `QD-05`, `QD-06`, `QD-07`, `SP-01`, `SP-02`, `SP-03`, `SP-04`, `SP-05`

## Technical-only codes (present in taxonomy, absent from supplied mapping)
- `FR-04` - Card-not-present fraud (online) (runtime falls back to default reason code `4555`)
- `QD-08` - Expired / spoiled goods received (runtime falls back to default reason code `4555`)

## Mapping-only codes (present in supplied mapping, absent from taxonomy)
- `FR-07` -> ['4517'] - preserved as supplied (retired code kept in supplied mapping); runtime normalizer resolves format variant
- `QD-1` -> ['4553'] - preserved as supplied (format variant of QD-01); runtime normalizer resolves format variant
- `XX-01` -> ['4555'] - preserved as supplied (unresolved supplied code); runtime normalizer resolves format variant

## Network reason codes referenced by the supplied mapping
- `4553` x17
- `4555` x4
- `4517` x2
- `4530` x2
- `4534` x2
- `4541` x2
- `4544` x2
- `4521` x2
- `4507` x1
- `4798` x1
- `4512` x1
- `4513` x1
- `4557` x1

## One-to-many mappings (internal type -> multiple reason codes)
- `FR-01` -> ['4507', '4798']

## Many-to-one mappings (multiple internal types -> same reason code)
- `4553` used by 17 internal types
- `4555` used by 4 internal types
- `4517` used by 2 internal types
- `4530` used by 2 internal types
- `4534` used by 2 internal types
- `4541` used by 2 internal types
- `4544` used by 2 internal types
- `4521` used by 2 internal types

## Unresolved discrepancies
- `QD-1`: format variant of `QD-01`. Preserved in mapping; runtime normalizes `QD-1` -> `QD-01` and logs the event.
- `FR-07`: retired in the final taxonomy but present in the supplied mapping. Preserved; never selected at runtime because no dispute classifies to it.
- `XX-01`: does not correspond to any taxonomy code. Preserved; runtime treats it as unresolved (default code path).
- `FR-04`: technical-only - no supplied mapping row; runtime uses default `4555` (logged).

## Conclusion
The supplied mapping is preserved verbatim and remains authoritative for network-code mapping. Runtime behaviour is deterministic: exact match, then format-variant normalization, then documented default fallback.
