"""
Affiliation metrics (A. Huet, J. M. Navarro, D. Rossi, "Local Evaluation of Time Series Anomaly
Detection Algorithms", KDD 2022), copied from the TAB benchmark's vendored copy.
"""
from .generics import convert_vector_to_events
from .metrics import pr_from_events

__all__ = ["convert_vector_to_events", "pr_from_events"]
