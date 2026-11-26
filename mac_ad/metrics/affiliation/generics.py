"""Helpers for the affiliation metrics (Huet et al., KDD 2022), as vendored in TAB."""
import math
from itertools import groupby
from operator import itemgetter


def convert_vector_to_events(vector):
    """0/1 vector -> list of half-open (start, stop) events."""
    positive_indexes = [idx for idx, val in enumerate(vector) if val > 0]
    events = []
    for _, g in groupby(enumerate(positive_indexes), lambda ix: ix[0] - ix[1]):
        cur_cut = list(map(itemgetter(1), g))
        events.append((cur_cut[0], cur_cut[-1]))
    return [(x, y + 1) for (x, y) in events]


def infer_Trange(events_pred, events_gt):
    if len(events_gt) == 0:
        raise ValueError("The gt events should contain at least one event")
    if len(events_pred) == 0:
        return infer_Trange(events_gt, events_gt)
    min_pred = min(x[0] for x in events_pred)
    min_gt = min(x[0] for x in events_gt)
    max_pred = max(x[1] for x in events_pred)
    max_gt = max(x[1] for x in events_gt)
    return (min(min_pred, min_gt), max(max_pred, max_gt))


def has_point_anomalies(events):
    if len(events) == 0:
        return False
    return min(x[1] - x[0] for x in events) == 0


def _sum_wo_nan(vec):
    return sum(e for e in vec if not math.isnan(e))


def _len_wo_nan(vec):
    return len([e for e in vec if not math.isnan(e)])
