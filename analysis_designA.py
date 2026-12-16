# -*- coding: utf-8 -*-
"""
Design A analysis: does the LLM name the region at the reported gaze
location? Frozen 2026-10-02, before the first evaluation participant;
extended 2026-11-25 (coding protocol designA-v2, supervisor answers).

WHAT IT COMPUTES
----------------
Unit: one coded fixation (data/coding/, written by /coder). Sessions:
evaluation sessions only (config.is_evaluation_session) that pass the
ONE inclusion rule (metrics_spec.inclusion); per stimulus, a stimulus
failing its data-loss / rate floor is dropped. ``--all-sessions`` is the
sensitivity analysis: the same figures on every recorded evaluation
session, excluded ones included (no spatial claim rests on it).

  pct_right     RIGHT / (RIGHT + WRONG), pooled over fixations
  pct_right_uw  RIGHT / (RIGHT + WRONG + UNCLEAR) = UNCLEAR counted WRONG;
                reported beside EVERY pct_right
  pct_unclear   UNCLEAR / (RIGHT + WRONG + UNCLEAR)
  per clip      the same, per stimulus
  blind-first   pct_right on blind-first units vs normal units, and the
                difference (normal − blind-first) = the inflation caused
                by seeing the claim before judging it; both ways
  fixed 1/2 deg the same figures with the verdict judged against a fixed
                1 or 2 deg circle instead of the session's error circle
                (coder's fixed-ring answer). RIGHT does not depend on the
                radius, so pct_right_uw is the same at every radius; only
                UNCLEAR vs WRONG moves.
  flag          share of coded fixations flagged CONFIDENT BUT AMBIGUOUS,
                and its split by verdict

PROTOCOL: only codes made under designA-v2 (centre rule, flag, fixed
rings; 2026-11-25) enter the figures. Older codes (no protocol field =
designA-v1) are counted and listed as awaiting a second look;
``--allow-v1`` lets them in as a DRY RUN (no flag, no fixed rings).

UNCERTAINTY: fixations within a participant are not independent, so
every interval is a PARTICIPANT-CLUSTER bootstrap (resample participants
with replacement, recompute the pooled ratio), B = 10,000, fixed seed,
95 % percentile interval.

FAILURE ANALYSIS: every WRONG verdict's free text is written to a CSV
for post-hoc classification, with its unit (time, position, clip,
participant, session accuracy).

Usage::

    python analysis_designA.py                 # first coder per file
    python analysis_designA.py --coder JA
    python analysis_designA.py --all-sessions  # sensitivity analysis
    python analysis_designA.py --allow-v1      # dry run incl. v1 codes
    python analysis_designA.py --include-dev   # dry run on pilot data
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import config
import metrics_spec as SPEC
from coding_report import verdict as _verdict

SEED = 20261002
N_BOOT = 10_000
CODING_DIR = os.path.join(config.DATA_DIR, "coding")
OUT_DIR = os.path.join(config.DATA_DIR, "analysis")
#: Coding protocol whose codes enter the figures (coder.html PROTOCOL).
PROTOCOL = "designA-v2"
#: Fixed tolerances of the check, in degrees, as stored by the coder.
FIXED_RADII = ("1deg", "2deg")


def _pooled(units: list, key: str = "v") -> dict:
    vs = [u.get(key) for u in units]
    r = sum(1 for v in vs if v == "correct")
    w = sum(1 for v in vs if v == "wrong")
    c = sum(1 for v in vs if v == "unclear")
    n = r + w + c
    return {"right": r, "wrong": w, "unclear": c, "n": n,
            "pct_right": 100.0 * r / (r + w) if (r + w) else None,
            "pct_right_uw": 100.0 * r / n if n else None,
            "pct_unclear": 100.0 * c / n if n else None}


def _boot(by_pid: dict, stat, n_boot: int = N_BOOT) -> "tuple | None":
    pids = sorted(by_pid)
    if len(pids) < 2:
        return None
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(pids), size=len(pids), replace=True)
        units = [u for i in pick for u in by_pid[pids[i]]]
        s = stat(units)
        if s is not None:
            vals.append(s)
    if not vals:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 1), round(float(hi), 1)


def _load_manifest(session: str) -> "dict | None":
    p = config.find_manifest(session)
    if not p:
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _fixed(c: dict) -> dict:
    """The coder's fixed-ring verdicts, normalised like the main one."""
    vf = c.get("verdict_fixed") if isinstance(c, dict) else None
    if not isinstance(vf, dict):
        return {k: None for k in FIXED_RADII}
    out = {}
    for k in FIXED_RADII:
        v = _verdict(vf.get(k)) if vf.get(k) else None
        out[k] = v if v in ("correct", "wrong", "unclear") else None
    return out


def collect(coder: "str | None", include_dev: bool,
            all_sessions: bool = False) -> tuple:
    """Coded units of the sessions in the analysis, and the exclusions.

    Every unit carries its coding ``protocol`` (``designA-v1`` when the
    code has none); filtering by protocol is the caller's decision.
    ``all_sessions`` keeps sessions that fail the inclusion rule (they
    are still listed in the exclusions, marked as kept).
    """
    units: list = []
    excluded: list = []
    seen = set()
    for path in sorted(glob.glob(os.path.join(CODING_DIR, "*.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            continue
        session, stim = rec.get("session"), rec.get("stimulus")
        if coder and rec.get("coder") != coder:
            continue
        if (session, stim) in seen:      # first coder only, unless --coder
            continue
        seen.add((session, stim))
        if not include_dev and not config.is_evaluation_session(session):
            excluded.append((session, stim, "not an evaluation session"))
            continue
        man = _load_manifest(session)
        if man is None:
            excluded.append((session, stim, "no manifest"))
            continue
        inc = SPEC.inclusion(man)
        s_inc = (inc["stimuli"].get(stim) or {"include": inc["include"],
                                               "reasons": []})
        included = inc["include"] and s_inc["include"]
        if not included:
            why = "; ".join(inc["reasons"] + s_inc["reasons"]) or "excluded"
            if not all_sessions:
                excluded.append((session, stim, why))
                continue
            excluded.append((session, stim,
                             why + " [KEPT: all-sessions analysis]"))
        pid = man.get("participant_id") or session.rsplit("_", 2)[0]
        for uid, c in (rec.get("codes") or {}).items():
            v = _verdict(c)
            if v not in ("correct", "wrong", "unclear"):
                continue
            c = c if isinstance(c, dict) else {}
            fx = _fixed(c)
            units.append({"pid": pid, "session": session, "stimulus": stim,
                          "unit": uid, "v": v,
                          "v_1deg": fx["1deg"], "v_2deg": fx["2deg"],
                          "protocol": c.get("protocol") or "designA-v1",
                          "flag": (bool(c.get("confident_ambiguous"))
                                   if "confident_ambiguous" in c else None),
                          "included": included,
                          "blind_first": bool(c.get("blind_first")),
                          "blind_naming": c.get("blind_naming"),
                          "claim": c.get("claim"),
                          "note": c.get("wrong_note"),
                          "t_start": c.get("t_start"), "x": c.get("x"),
                          "y": c.get("y"),
                          "accuracy_deg": inc.get("accuracy_deg"),
                          "coder": rec.get("coder"),
                          "coded_at_utc": c.get("coded_at_utc")})
    return units, excluded


def _by_pid(units: list) -> dict:
    d = defaultdict(list)
    for u in units:
        d[u["pid"]].append(u)
    return d


def _block(units: list, key: str = "v", n_boot: int = N_BOOT) -> dict:
    """Pooled figures with participant-cluster intervals, both ways."""
    bp = _by_pid(units)
    out = _pooled(units, key)
    for f in ("pct_right", "pct_right_uw", "pct_unclear"):
        out["ci95_" + f] = _boot(bp, lambda us, f=f: _pooled(us, key)[f],
                                 n_boot)
    return out


def _flag_block(units: list, n_boot: int = N_BOOT) -> dict:
    """Share flagged CONFIDENT BUT AMBIGUOUS, and its split by verdict."""
    us = [u for u in units if u.get("flag") is not None]
    if not us:
        return {"n": 0}

    def pct(xs):
        return 100.0 * sum(1 for u in xs if u["flag"]) / len(xs) if xs \
            else None
    return {"n": len(us), "flagged": sum(1 for u in us if u["flag"]),
            "pct_flagged": pct(us),
            "ci95_pct_flagged": _boot(_by_pid(us), pct, n_boot),
            "flagged_by_verdict": {
                v: sum(1 for u in us if u["flag"] and u["v"] == v)
                for v in ("correct", "wrong", "unclear")}}


def analyse(units: list, n_boot: int = N_BOOT) -> dict:
    """Every figure the Methods promise, from the selected units."""
    res = {"n_participants": len(_by_pid(units)), "n_units": len(units),
           "overall": _block(units, n_boot=n_boot), "per_clip": {}}
    for stim in sorted({u["stimulus"] for u in units}):
        res["per_clip"][stim] = _block(
            [u for u in units if u["stimulus"] == stim], n_boot=n_boot)

    def _diff(f):
        def d(us):
            a = _pooled([u for u in us if not u["blind_first"]])[f]
            b = _pooled([u for u in us if u["blind_first"]])[f]
            return None if a is None or b is None else a - b
        return d
    bp = _by_pid(units)
    res["blind_first"] = {
        "blind_first": _pooled([u for u in units if u["blind_first"]]),
        "normal": _pooled([u for u in units if not u["blind_first"]]),
        "inflation_pct_points": _diff("pct_right")(units),
        "ci95_inflation": _boot(bp, _diff("pct_right"), n_boot),
        "inflation_pct_points_uw": _diff("pct_right_uw")(units),
        "ci95_inflation_uw": _boot(bp, _diff("pct_right_uw"), n_boot)}
    res["fixed_tolerance"] = {}
    for k in FIXED_RADII:
        key = "v_" + k
        us = [u for u in units if u.get(key)]
        blk = _block(us, key, n_boot) if us else {"n": 0}
        blk["n_missing"] = len(units) - len(us)
        blk["per_clip"] = {
            stim: _pooled([u for u in us if u["stimulus"] == stim], key)
            for stim in sorted({u["stimulus"] for u in us})}
        res["fixed_tolerance"][k] = blk
    res["confident_ambiguous"] = _flag_block(units, n_boot)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coder", default=None)
    ap.add_argument("--include-dev", action="store_true",
                    help="DRY RUN on development/pilot sessions")
    ap.add_argument("--all-sessions", action="store_true",
                    help="sensitivity analysis: keep sessions that fail "
                         "the inclusion rule")
    ap.add_argument("--allow-v1", action="store_true",
                    help="DRY RUN: also count codes made before the "
                         "designA-v2 protocol")
    args = ap.parse_args()

    all_units, excluded = collect(args.coder, args.include_dev,
                                  args.all_sessions)
    old = [u for u in all_units if u["protocol"] != PROTOCOL]
    units = all_units if args.allow_v1 else [
        u for u in all_units if u["protocol"] == PROTOCOL]
    print("=" * 72)
    print("  DESIGN A — LLM names the region at the reported gaze location")
    print("  inclusion rule fixed %s (ruler: %s) · coding protocol %s"
          % (SPEC.INCLUSION.get("fixed_on"), SPEC.INCLUSION.get("ruler"),
             PROTOCOL))
    if args.all_sessions:
        print("  SENSITIVITY ANALYSIS: all recorded sessions, excluded ones "
              "kept — no spatial claim rests on this")
    if args.include_dev:
        print("  *** DRY RUN including development data — not a result ***")
    if args.allow_v1 and old:
        print("  *** DRY RUN including %d pre-%s codes — not a result ***"
              % (len(old), PROTOCOL))
    print("=" * 72)
    for s, st, why in excluded:
        print("  excluded: %s / %s — %s" % (s, st, why))
    if old and not args.allow_v1:
        by_rec = defaultdict(int)
        for u in old:
            by_rec[(u["session"], u["stimulus"])] += 1
        for (s, st), n in sorted(by_rec.items()):
            print("  awaiting second look (pre-%s codes, not counted): "
                  "%s / %s — %d units" % (PROTOCOL, s, st, n))
    if not units:
        print("\n  No coded fixations under %s in the analysed sessions yet."
              % PROTOCOL)
        return 1

    res = analyse(units)
    res.update(excluded=excluded, seed=SEED, n_boot=N_BOOT,
               protocol=PROTOCOL, allow_v1=args.allow_v1,
               n_units_other_protocol=len(old),
               all_sessions=args.all_sessions,
               inclusion_rule=SPEC.INCLUSION)

    f1 = lambda x: "-" if x is None else "%.1f" % x    # noqa: E731

    def both(r, pre="  "):
        print("%s%% RIGHT (of RIGHT+WRONG):      %s  CI %s" % (
            pre, f1(r.get("pct_right")), r.get("ci95_pct_right")))
        print("%s%% RIGHT (UNCLEAR as WRONG):    %s  CI %s" % (
            pre, f1(r.get("pct_right_uw")), r.get("ci95_pct_right_uw")))
        print("%s%% UNCLEAR (of all):            %s  CI %s" % (
            pre, f1(r.get("pct_unclear")), r.get("ci95_pct_unclear")))

    o = res["overall"]
    print("\n  participants %d · coded fixations %d"
          % (res["n_participants"], res["n_units"]))
    print("  RIGHT %d · WRONG %d · UNCLEAR %d" % (o["right"], o["wrong"],
                                                o["unclear"]))
    both(o)
    for stim, r in res["per_clip"].items():
        print("  %s (n=%d)" % (stim, r["n"]))
        both(r, "    ")
    b = res["blind_first"]
    print("  blind-first %% RIGHT %s / %s (UNCLEAR as WRONG) (n=%d) vs "
          "normal %s / %s (n=%d)"
          % (f1(b["blind_first"]["pct_right"]),
             f1(b["blind_first"]["pct_right_uw"]), b["blind_first"]["n"],
             f1(b["normal"]["pct_right"]), f1(b["normal"]["pct_right_uw"]),
             b["normal"]["n"]))
    print("    inflation %s pp, CI %s · UNCLEAR as WRONG %s pp, CI %s"
          % (f1(b["inflation_pct_points"]), b["ci95_inflation"],
             f1(b["inflation_pct_points_uw"]), b["ci95_inflation_uw"]))
    for k, r in res["fixed_tolerance"].items():
        print("  fixed %s circle (n=%d, %d without a fixed-ring verdict)"
              % (k.replace("deg", " deg"), r.get("n", 0), r["n_missing"]))
        if r.get("n"):
            print("    RIGHT %d · WRONG %d · UNCLEAR %d"
                  % (r["right"], r["wrong"], r["unclear"]))
            both(r, "    ")
    fl = res["confident_ambiguous"]
    if fl.get("n"):
        print("  confident but ambiguous: %d of %d = %s %%  CI %s  "
              "(by verdict: %s)" % (fl["flagged"], fl["n"],
                                    f1(fl["pct_flagged"]),
                                    fl["ci95_pct_flagged"],
                                    fl["flagged_by_verdict"]))

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = "_all-sessions" if args.all_sessions else ""
    jp = os.path.join(OUT_DIR, "designA%s_%s.json" % (tag, stamp))
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=str)
    cp = os.path.join(OUT_DIR, "designA%s_wrong_notes_%s.csv" % (tag, stamp))
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "session", "stimulus", "unit", "t_start",
                    "x", "y", "claim", "what_is_under_marker",
                    "blind_first", "confident_ambiguous", "verdict_1deg",
                    "verdict_2deg", "included", "accuracy_deg", "coder",
                    "coded_at_utc"])
        for u in units:
            if u["v"] == "wrong":
                w.writerow([u["pid"], u["session"], u["stimulus"], u["unit"],
                            u["t_start"], u["x"], u["y"], u["claim"],
                            u["note"], u["blind_first"], u["flag"],
                            u["v_1deg"], u["v_2deg"], u["included"],
                            u["accuracy_deg"], u["coder"], u["coded_at_utc"]])
    print("\n  written: %s\n           %s" % (jp, cp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
