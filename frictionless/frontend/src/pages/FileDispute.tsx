/* Card member dispute intake.

   Until now the product had no way for a customer to raise a dispute: intake
   was analyst-only, so the one role the product exists for was the one role
   that could not start anything.

   Two things this screen gets right that a plain form would not:

   1. YOU DISPUTE A CHARGE, NOT A MEMORY. The customer picks the transaction off
      their statement, so the case inherits the real merchant, product, SKU,
      listing image and reference description. That is what gives the vision
      engine something to compare a damage photograph against. Typing the
      purchase by hand produces a product with no reference data, and the
      product-condition dimension - the heaviest in the decision - then has
      nothing to weigh.

   2. IT DOES NOT NAVIGATE AWAY AFTER FILING. The engine starts on submit
      (services/jobs.start). The point worth showing is that it runs with nobody
      having picked the case up, so the customer watches it happen. */
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Send, ArrowLeft, ShieldCheck, Loader2, ArrowRight, Info, Receipt, Check,
} from "lucide-react";
import { api, fmtINR } from "../api";
import { getSession } from "../auth";
import { LiveResolution, EvidenceRequest, EvidenceWindows } from "../components/live";
import { ActionBadge } from "../components/shared";

/* These words map to engines/classifier.DROPDOWN_TO_CATEGORY. The engine does
   not trust this field - it classifies the free text and records any
   disagreement - so it is a hint that speeds the customer up, not a decision. */
const REASONS = [
  ["Item arrived damaged", "damaged"],
  ["Wrong item was sent", "wrong item"],
  ["Item never arrived", "not received"],
  ["Item not as described", "not as described"],
  ["Charged more than once", "duplicate"],
  ["Incorrect amount charged", "incorrect amount"],
  ["Refund never appeared", "refund"],
  ["I did not authorise this", "fraud"],
  ["Subscription I cancelled", "subscription charge"],
  ["Service was not provided", "service"],
];

export default function FileDispute() {
  const nav = useNavigate();
  const session = getSession();

  const [txns, setTxns] = useState<any[] | null>(null);
  const [picked, setPicked] = useState<any>(null);
  const [manual, setManual] = useState(false);

  const [form, setForm] = useState({
    description: "", dropdown_selection: "damaged",
    amount_inr: "", merchant_name: "", product_name: "",
  });
  const [filing, setFiling] = useState(false);
  const [error, setError] = useState("");
  const [filed, setFiled] = useState<any>(null);
  const [outcome, setOutcome] = useState<any>(null);

  useEffect(() => {
    api.get("/api/my/transactions")
      .then(r => setTxns(r.transactions || []))
      .catch(() => setTxns([]));
  }, []);

  const set = (k: string) => (e: any) => setForm({ ...form, [k]: e.target.value });

  const amountShown = picked ? picked.amount_inr : parseFloat(form.amount_inr);

  const submit = async (e: any) => {
    e.preventDefault();
    setError("");
    if (!picked && !manual) { setError("Choose the charge you want to dispute."); return; }
    if (form.description.trim().length < 15) {
      setError("Please describe what happened in a sentence or two — the engine reads this text to categorise your dispute.");
      return;
    }
    if (!picked && !(parseFloat(form.amount_inr) > 0)) {
      setError("Enter the amount you were charged."); return;
    }

    setFiling(true);
    try {
      const out = await api.post("/api/disputes", {
        description: form.description.trim(),
        dropdown_selection: form.dropdown_selection,
        transaction_id: picked?.id ?? null,
        amount_inr: picked ? picked.amount_inr : parseFloat(form.amount_inr),
        customer_name: session?.user.display_name || "Card Member",
        merchant_name: picked?.merchant_name || form.merchant_name.trim() || "Unnamed merchant",
        product_name: picked?.product_name || form.product_name.trim() || "Unspecified product",
      });
      setFiled(out);
    } catch (e: any) {
      setError(`Could not file this dispute: ${e.message}`);
    } finally { setFiling(false); }
  };

  /* ---------- after filing: the engine is already working ---------- */
  if (filed) {
    return (
      <div className="page" style={{ maxWidth: 780 }}>
        <div className="page-head">
          <div>
            <h1>Your dispute is being reviewed</h1>
            <div className="sub">
              Filed for {fmtINR(amountShown)}. We started working out what your
              dispute needs the moment you pressed send — and we've asked the
              merchant for their side too.
            </div>
          </div>
        </div>

        {/* Who was told, and - in a demo where one person plays every part -
            how to go and answer as them. A dispute filed against SoundMax is
            invisible to ElectroMart no matter how many times you reload, and
            that was the single most confusing thing about the flow. */}
        {filed.merchant?.name && (
          <div className="handoff">
            <span className="handoff-k">Notified</span>
            <span className="handoff-v">{filed.merchant.name}</span>
            {filed.merchant.demo_login && (
              <span className="handoff-hint">
                to answer as them, sign in as <code>{filed.merchant.demo_login}</code>
              </span>
            )}
          </div>
        )}

        <LiveResolution disputeId={filed.id} tone="customer"
                        onDone={p => { if (p.action) setOutcome(p); }} />

        {/* Both clocks, and who the case is waiting on. */}
        <EvidenceWindows disputeId={filed.id} viewer="card_member" />

        {/* What the engine needs from THIS customer, with upload. */}
        <EvidenceRequest caseId={filed.id} />

        {outcome && (
          <div className="panel mt">
            <div className="panel-head">
              <h3><ShieldCheck size={13} /> Outcome</h3>
              <ActionBadge action={outcome.action} />
            </div>
            <div className="panel-body">
              <div className="notice info">
                <Info size={13} />
                <span>The full reasoning — every piece of evidence, which way it
                      counted, and the rule behind it — is on your case page.</span>
              </div>
              <button className="btn btn-primary mt"
                      onClick={() => nav(`/cardmember/case/${filed.id}`)}>
                See why this was decided <ArrowRight size={13} />
              </button>
            </div>
          </div>
        )}

        <div className="mt">
          <button className="btn btn-ghost btn-sm" onClick={() => nav("/cardmember")}>
            <ArrowLeft size={12} /> Back to my disputes
          </button>
        </div>
      </div>
    );
  }

  const available = (txns || []).filter(t => !t.disputes);

  /* ---------- the intake form ---------- */
  return (
    <div className="page" style={{ maxWidth: 760 }}>
      <div className="page-head">
        <div>
          <h1>File a dispute</h1>
          <div className="sub">
            Pick the charge, tell us what happened. We start reviewing immediately
            and tell you exactly what evidence would help.
          </div>
        </div>
        <button className="btn btn-ghost btn-sm" onClick={() => nav("/cardmember")}>
          <ArrowLeft size={12} /> Cancel
        </button>
      </div>

      <form onSubmit={submit}>
        {/* ---- step 1: which charge ---- */}
        <div className="panel">
          <div className="panel-head">
            <h3><Receipt size={13} /> Which charge?</h3>
            <span className="hint">{available.length} available to dispute</span>
          </div>
          <div className="panel-body">
            {txns === null && <div className="muted small">Loading your charges…</div>}

            {txns !== null && available.map(t => (
              <div key={t.id}
                   className={`txn-pick ${picked?.id === t.id ? "on" : ""}`}
                   onClick={() => { setPicked(t); setManual(false); }}>
                <span className="txn-check">{picked?.id === t.id && <Check size={12} />}</span>
                <div className="txn-main">
                  <div className="txn-title">{t.product_name || "Purchase"}</div>
                  <div className="txn-sub">
                    {t.merchant_name} · {(t.txn_ts || "").slice(0, 10)}
                    {t.sku && <> · <span className="mono">{t.sku}</span></>}
                  </div>
                </div>
                <div className="txn-amt num">{fmtINR(t.amount_inr)}</div>
              </div>
            ))}

            {txns !== null && available.length === 0 && (
              <div className="notice info"><Info size={13} />
                <span>Every charge on your account already has a dispute open.
                      You can still describe a purchase manually below.</span></div>
            )}

            <div className={`txn-pick manual ${manual ? "on" : ""}`}
                 onClick={() => { setManual(true); setPicked(null); }}>
              <span className="txn-check">{manual && <Check size={12} />}</span>
              <div className="txn-main">
                <div className="txn-title">My purchase isn’t listed</div>
                <div className="txn-sub">
                  I’ll type the details — note that without the merchant’s product
                  record we have less to check a photo against.
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* ---- step 2: what went wrong ---- */}
        <div className="panel mt">
          <div className="panel-head"><h3>What went wrong?</h3></div>
          <div className="panel-body">
            <div className="field">
              <label>Reason</label>
              <select value={form.dropdown_selection} onChange={set("dropdown_selection")}>
                {REASONS.map(([label, value]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
              <div className="field-hint">
                A starting point only — we read your description below and correct
                this ourselves if it points somewhere else.
              </div>
            </div>

            <div className="field mt">
              <label>Describe what happened</label>
              <textarea rows={5} value={form.description} onChange={set("description")}
                        placeholder="The headphones arrived with the left earcup cracked and the headband hinge snapped. The box was crushed on one corner when the courier handed it over." />
              <div className="field-hint">
                Write it in your own words. This text is what the classifier reads —
                detail about the item and its condition genuinely improves the outcome.
              </div>
            </div>

            {manual && (
              <>
                <div className="form-row mt">
                  <div className="field">
                    <label>Amount charged (₹)</label>
                    <input type="number" min="1" step="0.01" value={form.amount_inr}
                           onChange={set("amount_inr")} placeholder="7499" />
                  </div>
                  <div className="field">
                    <label>Merchant</label>
                    <input value={form.merchant_name} onChange={set("merchant_name")}
                           placeholder="ElectroMart" />
                  </div>
                </div>
                <div className="field mt">
                  <label>What did you buy?</label>
                  <input value={form.product_name} onChange={set("product_name")}
                         placeholder="Sony WH-1000XM4 wireless headphones" />
                </div>
              </>
            )}

            {error && <div className="notice warn mt"><span>{error}</span></div>}

            <div className="notice info mt">
              <ShieldCheck size={13} />
              <span>Any photo or receipt you send is encrypted before it is stored
                    and is readable only by people authorised to review your case.</span>
            </div>

            <button className="btn btn-primary mt" type="submit" disabled={filing}>
              {filing ? <><Loader2 size={13} className="spin" /> Filing…</>
                      : <><Send size={13} /> File dispute
                          {picked && <> for {fmtINR(picked.amount_inr)}</>}</>}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
