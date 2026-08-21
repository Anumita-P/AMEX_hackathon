"""Two-stage zero-shot classification structure.

These tests are about the ROUTING, not about BART's accuracy: they stub the
transformers pipeline so they run without torch, weights, or a GPU. What they
pin down is the property that made the real classifier wrong before - scoring
36 near-synonymous labels in one softmax - and the contract that a second pass
happens inside the winning category.

Accuracy itself is measured against the curated cases in
`scripts/run_evaluation.py`, where a real model can actually be loaded.
"""
from __future__ import annotations

import sys
import types

import pytest


class _FakePipeline:
    """Records each call and returns a scripted winner.

    `winners` maps a frozenset of candidate labels to the label that should win;
    anything unscripted returns the first candidate.
    """

    def __init__(self, winners=None):
        self.calls = []
        self.winners = winners or {}

    def __call__(self, text, labels, multi_label=False, hypothesis_template=None):
        self.calls.append({"labels": list(labels), "template": hypothesis_template,
                           "multi_label": multi_label})
        want = self.winners.get(frozenset(labels))
        ordered = ([want] + [l for l in labels if l != want]) if want in labels else list(labels)
        n = len(ordered)
        # Descending scores that sum to 1, mimicking a softmax over candidates.
        scores = [(n - i) / (n * (n + 1) / 2) for i in range(n)]
        return {"labels": ordered, "scores": scores}


def _make_classifier(monkeypatch, winners=None):
    """Build a BARTMNLIClassifier with the HF pipeline and torch stubbed out."""
    fake = _FakePipeline(winners)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.pipeline = lambda *a, **k: fake
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from app.models.classification.bart_mnli import BARTMNLIClassifier

    return BARTMNLIClassifier(), fake


def test_classification_runs_two_passes_not_one(monkeypatch):
    """The regression this guards: one softmax over all 36 types diluted the
    probability mass and picked the wrong label at ~0.15 confidence."""
    clf, fake = _make_classifier(monkeypatch)
    clf.classify("the laptop arrived with a cracked screen")

    assert len(fake.calls) == 2, "expected a category pass then a within-category pass"
    first, second = fake.calls
    assert len(first["labels"]) > len(second["labels"])
    # The second pass must be confined to one category's types.
    assert len(second["labels"]) < 12


def test_second_pass_is_confined_to_the_winning_category(monkeypatch):
    clf, fake = _make_classifier(monkeypatch)
    # Force stage 1 to pick a Quality & Description type.
    all_labels = frozenset(clf._labels.values())
    clf, fake = _make_classifier(monkeypatch, {all_labels: clf._labels["QD-03"]})

    result = clf.classify("wrong item arrived")
    assert result.type_code.startswith("QD")

    qd_codes = {c for c in clf._labels if c.startswith("QD-")}
    second_labels = set(fake.calls[1]["labels"])
    assert second_labels == {clf._rich[c] for c in qd_codes}


def test_domain_hypothesis_template_is_used(monkeypatch):
    """The generic 'This example is {}.' default measurably underperformed."""
    clf, fake = _make_classifier(monkeypatch)
    clf.classify("charged twice for one order")
    for call in fake.calls:
        assert call["template"] == "This dispute is about {}."
        assert "{}" in call["template"]


def test_second_pass_uses_keyword_enriched_hypotheses(monkeypatch):
    """Terse labels make poor NLI hypotheses; stage 2 adds taxonomy keywords."""
    clf, fake = _make_classifier(monkeypatch)
    clf.classify("charged twice for one order")
    second = fake.calls[1]["labels"]
    assert any("(" in l for l in second), "expected keyword-enriched hypotheses"


def test_result_reports_a_valid_code_and_bare_label(monkeypatch):
    """The user-facing label stays the clean taxonomy label, not the enriched
    hypothesis text used internally."""
    clf, fake = _make_classifier(monkeypatch)
    r = clf.classify("the package never arrived")
    assert r.type_code in clf._labels
    assert r.label == clf._labels[r.type_code]
    assert "(" not in r.label
    assert 0.0 <= r.confidence <= 1.0
    for row in r.ranked:
        assert row["code"] in clf._labels
        assert row["label"] == clf._labels[row["code"]]


def test_candidate_codes_restriction_is_honoured(monkeypatch):
    """Callers can narrow the candidate set; nothing outside it may be scored."""
    clf, fake = _make_classifier(monkeypatch)
    allowed = ["QD-01", "QD-02", "QD-03"]
    r = clf.classify("cracked screen", candidate_codes=allowed)
    assert r.type_code in allowed
    for call in fake.calls:
        assert set(call["labels"]) <= {clf._labels[c] for c in allowed} | {
            clf._rich[c] for c in allowed}


def test_single_candidate_does_not_crash(monkeypatch):
    """A one-type category must not attempt a meaningless second pass."""
    clf, fake = _make_classifier(monkeypatch)
    r = clf.classify("cracked screen", candidate_codes=["QD-01"])
    assert r.type_code == "QD-01"
    assert len(fake.calls) == 1
