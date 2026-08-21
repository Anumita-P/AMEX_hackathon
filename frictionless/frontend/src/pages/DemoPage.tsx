import { useEffect, useState } from "react";
import { PlaySquare } from "lucide-react";
import { api, fmtINR } from "../api";
import { ActionBadge } from "../components/shared";
import CaseWorkspace from "./CaseWorkspace";

/** Humanize a demo_key like "rahul-damaged-laptop" -> "Damaged Laptop".
 *  (Drops the leading name token; the person is shown separately.) */
function scenarioTitle(demoKey: string): string {
  const tokens = (demoKey || "").split("-");
  const scenario = tokens.length > 1 ? tokens.slice(1) : tokens;
  return scenario.map(t => t.charAt(0).toUpperCase() + t.slice(1)).join(" ");
}

export default function DemoPage() {
  const [cases, setCases] = useState<any[]>([]);
  const [active, setActive] = useState<string>("");

  useEffect(() => {
    // Scenarios come from the data - nothing hard-coded to a fixed count, so this
    // keeps working if the curated set grows from 8 to 20 to 1,000+.
    api.get("/api/demo/cases").then(r => {
      setCases(r.cases);
      if (r.cases.length) setActive(prev => prev || r.cases[0].demo_key);
    });
  }, []);

  const activeCase = cases.find(c => c.demo_key === active);

  return (
    <div>
      <div className="demo-bar">
        <div className="demo-bar-inner">
          <div className="d-title">
            <PlaySquare size={13} color="#1677FF" /> DEMO SCENARIOS
            <span className="d-sub">Select a scenario to review</span>
          </div>
          <div className="chip-row">
            {cases.map(c => (
              <button key={c.demo_key} className={`chip ${active === c.demo_key ? "active" : ""}`}
                      onClick={() => setActive(c.demo_key)}>
                <span className="c-text">
                  <span className="c-title">{scenarioTitle(c.demo_key)}</span>
                  <span className="c-sub">{c.customer_name} · {fmtINR(c.amount_inr)}</span>
                </span>
                {c.decision_action && <ActionBadge action={c.decision_action} size="sm" />}
              </button>
            ))}
          </div>
        </div>
      </div>
      {activeCase
        ? <CaseWorkspace key={activeCase.id} portal="analyst" caseId={activeCase.id} />
        : <div className="page muted">Loading demo scenarios…</div>}
    </div>
  );
}
