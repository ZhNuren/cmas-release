"""Site choice by leave-one-support-out (LOO) and the strength rule.

Task = {prompt: [Support, ...]} (one or more classes). Only valid supports (see collect.py) count.

Strength (never searched), one alpha per task and site:
    alpha(site) = mean over support pairs of rms(a) / mean over classes of rms(V_c)
where a = text-only activation of a support pair and V_c = mean v of class c. For decoder.{i}.block both rms are
joint over its 201 rows (200 queries + presence).

LOO unit = (class c, held-out support h): V = mean v of c's other supports; alpha from the split's training pairs
(mean rms(a) over all pairs except h / mean rms(V_k) over the classes with V_c replaced by V without h); the
proxy is the Dice of SAM3's default output on h with alpha * V added at the site, minus the text-only Dice. The
task's site is the one with the best mean gain over all units; it is used only if that gain is > 0.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from .hooks import AddVectors
from .metrics import dice
from .sites import SITES, all_parts, site_parts


def rms(x):
    return float(x.float().pow(2).mean().sqrt())


def joint_rms(vals, counts):
    n = sum(counts)
    return float(np.sqrt(sum(x ** 2 * k for x, k in zip(vals, counts)) / n))


def _rows(site, v_example):
    ps = site_parts(site)
    return [v_example[p].shape[0] if len(ps) > 1 else 1 for p in ps]


def mean_vector(recs, part):
    return sum(r.v[part].float() for r in recs) / len(recs)


def valid_by_class(task):
    return {c: [s for s in ss if s.valid] for c, ss in task.items()}


def vstats(task, sites=SITES):
    """{site: {"rms_a": [per valid support pair], "rms_V": {class: rms(V_c)}}} (classes with >= 1 valid support)."""
    res = {s: {"rms_a": [], "rms_V": {}} for s in sites}
    for c, recs in valid_by_class(task).items():
        if not recs:
            continue
        for s in sites:
            ps = site_parts(s)
            rows = _rows(s, recs[0].v)
            for r in recs:
                res[s]["rms_a"].append(joint_rms([r.arms[p] for p in ps], rows))
            res[s]["rms_V"][c] = joint_rms([rms(mean_vector(recs, p)) for p in ps], rows)
    return res


def task_alpha(stats_site, r=1.0):
    """Test-time alpha of one site from its vstats entry (None if the class vectors are zero there)."""
    rv = float(np.mean(list(stats_site["rms_V"].values())))
    if not stats_site["rms_a"] or rv <= 1e-8:
        return None
    return r * float(np.mean(stats_site["rms_a"])) / rv


def loo_vector(others, held, c, site, stats_site):
    """Scaled LOO vector {part: alpha * V} and alpha for unit (class c, held-out support ``held``), or (None, None)."""
    ps = site_parts(site)
    V = [mean_vector(others, p) for p in ps]
    rows = [v.shape[0] if len(ps) > 1 else 1 for v in V]
    a_h = joint_rms([held.arms[p] for p in ps], rows)
    rv_c = joint_rms([rms(v) for v in V], rows)
    ra = (sum(stats_site["rms_a"]) - a_h) / (len(stats_site["rms_a"]) - 1)
    rvs = dict(stats_site["rms_V"])
    rvs[c] = rv_c
    rv = float(np.mean(list(rvs.values())))
    if rv <= 1e-8 or rv_c <= 1e-8:
        return None, None
    alpha = ra / rv
    return {p: alpha * v for p, v in zip(ps, V)}, alpha


@dataclass
class SearchResult:
    site: Optional[str]                  # chosen site, None = no site improves the supports (use text-only)
    gain: Optional[float]                # mean LOO Dice gain of the chosen (or best) site
    ranking: List[dict]                  # per site: delta (mean gain), up, down, n_units, alpha_mean
    units: List[dict] = field(default_factory=list)   # per unit: class, held-out name, base Dice, delta/alpha per site


def loo_search(sam, task, sites=SITES, chunk=5, log=print):
    """Leave-one-support-out site search. Sites of one unit are scored in batched forwards of chunk + 1 copies of the
    prompt (copy 0 text-only, copy j steered at site j only)."""
    stats = vstats(task, sites)
    steer = AddVectors(sam.model, all_parts(sites))
    units = []
    try:
        vb = valid_by_class(task)
        n_units = sum(len(r) for r in vb.values() if len(r) > 1)
        for c, recs in vb.items():
            for h in recs:
                others = [s for s in recs if s is not h]
                if not others:
                    continue
                row = {"prompt": c, "held": h.name, "n_vec": len(others), "delta": {}, "alpha": {}, "base": None}
                plan_sites = []
                for s in sites:
                    sv, al = loo_vector(others, h, c, s, stats[s])
                    if sv is not None:
                        plan_sites.append((s, sv, al))
                state = sam.encode(h.image)
                gt = torch.from_numpy(np.asarray(h.mask, bool)).to(sam.device)
                for k0 in range(0, len(plan_sites), chunk):
                    ch = plan_sites[k0:k0 + chunk]
                    steer.plan = {}
                    for j, (s, sv, al) in enumerate(ch):
                        for p, v in sv.items():
                            steer.plan.setdefault(p, []).append((j + 1, v.to(sam.device)))
                    try:
                        masks = sam.default_masks_batched(state, c, len(ch) + 1)
                    finally:
                        steer.plan = {}
                    if row["base"] is None:
                        row["base"] = dice(masks[0], gt)
                    for j, (s, sv, al) in enumerate(ch):
                        row["delta"][s] = dice(masks[j + 1], gt) - row["base"]
                        row["alpha"][s] = al
                del state
                units.append(row)
                if log:
                    best = max(row["delta"].items(), key=lambda x: x[1]) if row["delta"] else (None, 0)
                    base = "n/a" if row["base"] is None else f"{row['base']:.3f}"
                    log(f"LOO unit {len(units)}/{n_units} {c!r} {h.name}: text-only Dice {base}, "
                        f"best site here {best[0]} ({best[1]:+.3f})")
    finally:
        steer.remove()
    return select(units, sites)


def select(units, sites=SITES):
    """Mean gain per site over all units (each unit weight 1); best site if its gain > 0 else None."""
    ranking = []
    for s in sites:
        d = [u["delta"][s] for u in units if s in u["delta"]]
        if not d:
            continue
        ranking.append({"site": s, "delta": float(np.mean(d)), "up": int(sum(x > 0 for x in d)),
                        "down": int(sum(x < 0 for x in d)), "n_units": len(d),
                        "alpha_mean": float(np.mean([u["alpha"][s] for u in units if s in u["alpha"]]))})
    ranking.sort(key=lambda x: -x["delta"])   # stable: ties keep the site order
    if not ranking:
        return SearchResult(None, None, [], units)
    best = ranking[0]
    return SearchResult(best["site"] if best["delta"] > 0 else None, best["delta"], ranking, units)
