import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle, BookOpen, CheckCircle2, ChevronLeft, FileWarning,
  Loader2, RefreshCw, ShieldCheck,
} from "lucide-react";

import { api } from "../api";

/**
 * Where the evidence matrix meets the rulebook.
 *
 * `evidence_rules.yaml` decides what each dispute type requires, and until now
 * the only reason it said what it said was that somebody typed it. Amex already
 * publishes this per reason code; this screen shows the two side by side and
 * lets an analyst promote the rows they accept.
 *
 * Nothing here writes config on its own, deliberately. The current extraction
 * yields ZERO merchant requirements for C32 (goods damaged or defective) - the
 * regulations do specify them, the parser lost the section. Applied unreviewed,
 * every damage dispute would stop asking the merchant for anything and their
 * burden would be discharged by default. So: refresh proposes, a human decides.
 */

type Row = {
  item: string | null;
  party: string;
  requirement: string;
  note: string;
  confidence: number;
  is_new_item: boolean;
  status: "would_add" | "already_required" | "unmatched";
  reason_code: string;
  au_code: string | null;
  reason_split: string | null;
  citation: string | null;
  source_url: string | null;
  version_sha256: string | null;
};

type TypeBlock = {
  internal_type: string;
  label: string;
  au_codes: string[];
  reason_codes: string[];
  rows: Row[];
  in_force_not_in_rulebook: { item: string; party: string; critical: boolean }[];
  counts: { would_add: number; already_required: number; unmatched: number };
};

const key = (t: string, r: Row, i: number) => `${t}::${r.item ?? "?"}::${i}`;

export default function RulesReview() {
  const [data, setData] = useState<any>(null);
  const [picked, setPicked] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState<"" | "load" | "refresh" | "promote">("load");
  const [msg, setMsg] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});

  const load = async () => {
    setBusy("load");
    try {
      setData(await api.get("/api/rules/review"));
    } catch (e: any) {
      setMsg(`Could not load the review: ${e.message}`);
    } finally {
      setBusy("");
    }
  };

  useEffect(() => { load(); }, []);

  const refresh = async () => {
    setBusy("refresh"); setMsg("");
    try {
      const out = await api.post("/api/rules/refresh", {});
      setMsg(`Re-read ${out.source ?? "the rulebook"}. ${out.note}`);
      setPicked({});
      await load();
    } catch (e: any) {
      setMsg(`Refresh failed: ${e.message}`);
    } finally {
      setBusy("");
    }
  };

  const promote = async () => {
    const selections: any[] = [];
    (data?.types ?? []).forEach((t: TypeBlock) =>
      t.rows.forEach((r, i) => {
        if (r.status === "would_add" && r.item && picked[key(t.internal_type, r, i)]) {
          selections.push({
            internal_type: t.internal_type, item: r.item, party: r.party,
            kind: r.party === "card_member" ? "document" : "document",
            critical: false, requirement: r.requirement,
            citation: r.citation, version_sha256: r.version_sha256,
          });
        }
      }));
    if (!selections.length) { setMsg("Nothing selected."); return; }
    setBusy("promote"); setMsg("");
    try {
      const out = await api.post("/api/rules/promote", { selections });
      setMsg(`Promoted ${out.applied_count} requirement(s) into the evidence `
        + `matrix${out.skipped_count ? `, skipped ${out.skipped_count}` : ""}. `
        + `Each carries its citation.`);
      setPicked({});
      await load();
    } catch (e: any) {
      setMsg(`Promotion failed: ${e.message}`);
    } finally {
      setBusy("");
    }
  };

  const selectedCount = Object.values(picked).filter(Boolean).length;

  if (!data && busy === "load") {
    return <div className="page"><div className="panel"><div className="panel-body">
      <Loader2 size={14} className="spin" /> Loading the review…
    </div></div></div>;
  }

  if (data && !data.available) {
    return <div className="page"><div className="panel"><div className="panel-body">
      <div className="notice warn"><AlertTriangle size={13} /><span>{data.reason}</span></div>
    </div></div></div>;
  }

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <Link to="/analyst" className="btn btn-ghost btn-sm">
            <ChevronLeft size={13} /> Back
          </Link>
          <h2 style={{ marginTop: 8 }}>
            <BookOpen size={16} /> Evidence requirements — rulebook vs. what we ask for
          </h2>
          <div className="hint">
            {data?.source}
            {data?.version_sha256 &&
              <> · <code>{String(data.version_sha256).slice(0, 12)}</code></>}
            {data?.status && <> · proposal status <b>{data.status}</b></>}
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn btn-ghost" onClick={refresh} disabled={!!busy}>
            {busy === "refresh" ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
            {busy === "refresh" ? " Re-reading…" : " Check the rulebook"}
          </button>
          <button className="btn btn-primary" onClick={promote}
                  disabled={!!busy || !selectedCount}>
            {busy === "promote" ? <Loader2 size={13} className="spin" /> : <CheckCircle2 size={13} />}
            {busy === "promote" ? " Promoting…" : ` Promote ${selectedCount || ""}`}
          </button>
        </div>
      </div>

      {msg && <div className="notice info"><span>{msg}</span></div>}

      {/* The runtime never reads the derivation. Say so on the screen, because
          this is the property that makes the whole design safe. */}
      <div className="notice good">
        <ShieldCheck size={13} />
        <span>
          Checking the rulebook changes <b>nothing</b> in the running system — it
          only re-derives a proposal. Requirements decide whether a dispute can
          auto-resolve, so they change only when you promote a row here.
        </span>
      </div>

      {data?.translation && !data.translation.consistent && (
        <div className="notice warn"><AlertTriangle size={13} />
          <span>Code translation disagrees with the document's own ISO codes:
            {" "}{JSON.stringify(data.translation.disagree)}</span></div>
      )}

      {/* An empty side is a parser gap, and the dangerous kind: an empty
          merchant list would discharge the merchant's burden by default. */}
      {(data?.extraction_warnings ?? []).length > 0 && (
        <div className="panel mt">
          <div className="panel-head">
            <h3><FileWarning size={13} /> Incomplete extraction — do not read these as "no requirement"</h3>
            <span className="hint">{data.extraction_warnings.length} gap(s)</span>
          </div>
          <div className="panel-body">
            {data.extraction_warnings.map((w: any, i: number) => (
              <div className="evreq" key={i}>
                <div className="evreq-main">
                  <div className="evreq-label">
                    {w.reason_code} → {w.au_code} · {w.title}
                    <span className="badge tone-amber" style={{ marginLeft: 7 }}>
                      no {w.party.replace("_", " ")} requirements parsed
                    </span>
                  </div>
                  <div className="evreq-why">{w.detail}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="hint mt">
        {data?.totals?.would_add ?? 0} requirement(s) the rulebook asks for that we
        do not · {data?.totals?.types_reviewed ?? 0} dispute types reviewed
      </div>

      {(data?.types ?? []).map((t: TypeBlock) => {
        const isOpen = open[t.internal_type] ?? (t.counts.would_add > 0);
        return (
          <div className="panel mt" key={t.internal_type}>
            <div className="panel-head" style={{ cursor: "pointer" }}
                 onClick={() => setOpen({ ...open, [t.internal_type]: !isOpen })}>
              <h3>
                {t.internal_type} — {t.label}
                <span className="hint" style={{ marginLeft: 8 }}>
                  Amex {t.au_codes.join(", ")} · from {t.reason_codes.join(", ")}
                </span>
              </h3>
              <span className="hint">
                {t.counts.would_add > 0 &&
                  <span className="badge tone-amber">{t.counts.would_add} not asked for</span>}
                {" "}<span className="badge">{t.counts.already_required} already required</span>
              </span>
            </div>
            {isOpen && (
              <div className="panel-body">
                {t.rows.map((r, i) => {
                  const k = key(t.internal_type, r, i);
                  const addable = r.status === "would_add" && !!r.item;
                  return (
                    <div className={`evreq ${r.status === "already_required" ? "supplied" : ""}`} key={k}>
                      <div className="evreq-main">
                        <div className="evreq-label">
                          {addable && (
                            <input type="checkbox" checked={!!picked[k]}
                                   style={{ marginRight: 8 }}
                                   onChange={e => setPicked({ ...picked, [k]: e.target.checked })} />
                          )}
                          {r.item ?? <i>no matching item</i>}
                          <span className="badge" style={{ marginLeft: 7 }}>{r.party.replace("_", " ")}</span>
                          {r.status === "already_required" &&
                            <span className="badge tone-green" style={{ marginLeft: 5 }}>already required</span>}
                          {r.status === "would_add" &&
                            <span className="badge tone-amber" style={{ marginLeft: 5 }}>not asked for</span>}
                          {r.is_new_item &&
                            <span className="badge tone-amber" style={{ marginLeft: 5 }}>new item</span>}
                        </div>
                        {/* The rulebook's own words - the thing that justifies the row. */}
                        <div className="evreq-why">“{r.requirement}”</div>
                        <div className="evreq-why" style={{ opacity: .75 }}>
                          {r.citation}{r.reason_split ? ` · ${r.reason_split}` : ""}
                          {" · match confidence "}{(r.confidence * 100).toFixed(0)}%
                          {r.note ? ` · ${r.note}` : ""}
                        </div>
                      </div>
                    </div>
                  );
                })}

                {t.in_force_not_in_rulebook.length > 0 && (
                  <div className="notice warn mt">
                    <AlertTriangle size={13} />
                    <span>
                      In force but not found in this extraction:{" "}
                      <b>{t.in_force_not_in_rulebook.map(x => x.item).join(", ")}</b>.
                      {" "}These are <b>not</b> proposed for removal — where a party's
                      list came back empty the parser is the likelier explanation,
                      and dropping a requirement silently discharges someone's
                      burden.
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
