"""Hosted-model adapters.

Everything in this package talks to an external API, which makes it the one
part of the system that is NOT offline-first. Each adapter therefore reports
its own availability honestly and every caller has a local fallback, so a
missing key or a dead network degrades a stage rather than failing a dispute.
"""
