"""Rulebook-derived configuration: translate, diff, and promote.

Requirements decide whether a dispute can auto-resolve, so nothing in this
package writes runtime config on its own. It derives a PROPOSAL from the
published regulations, shows a human exactly how it differs from what is in
force, and applies only the rows that human accepts.
"""
