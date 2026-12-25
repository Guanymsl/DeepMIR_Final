#!/usr/bin/env python3
"""Render g1b_result.json (written by g1b_analyze.py) as a markdown report of all labels and numbers.

  python g1b_render.py <path to g1b_result.json>

The report goes to stdout: ASCII, LF line ends, same bytes for the same input. Standard library only.
Formats: estimates, shares, ratios, intervals and sd with 4 decimals; z with 3; integers as integers;
constants, eta and the "Other fields" table with full precision. Non-ASCII characters are written as \\uXXXX.
Exit code 0: report written. 1: a required key is missing (named on stderr). 2: usage or unreadable input.
"""
import json
import sys

HEADER = ("Rendered from g1b_result.json; numbers and labels only. "
          "Reading rules: G1B_PREREG.md Sections 6-7 and G1B_POSTSTAMP_NOTES.md.")
LEVELS = ("0.8", "0.6", "0.4")
LB = "0.6"
WEIGHTS = ("lin", "exp", "om4", "eqp")
DECISION = WEIGHTS[:3]
EST_FIELDS = ("value", "ci95", "boot_sd", "frac_denominator_zero_or_sign_change", "tag")


class MissingKey(Exception):
    pass


def dotted(path):
    return ".".join(str(k) for k in path)


def esc(s):
    """ASCII form of a string: printable ASCII unchanged, everything else as \\uXXXX (surrogate pairs above U+FFFF)."""
    return "".join(c if 32 <= ord(c) < 127 else json.dumps(c)[1:-1] for c in s)


def full(x):
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, str):
        return esc(x)
    if isinstance(x, (int, float)):
        return repr(x)
    return "{}" if isinstance(x, dict) else "[]"


def dec(x, n=4):
    return f"{x:.{n}f}" if isinstance(x, float) else full(x)


def cell(s):
    return s.replace("|", "\\|")


def leaves(obj, path=()):
    """(path, value) of every leaf; an empty dict or list is a leaf."""
    if isinstance(obj, dict) and obj:
        for k in sorted(obj):
            yield from leaves(obj[k], path + (k,))
    elif isinstance(obj, list) and obj:
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    else:
        yield path, obj


class Report:
    def __init__(self, data):
        self.data, self.used, self.out = data, set(), []

    # ---- access: every read is checked and recorded
    def node(self, path):
        x = self.data
        for i, k in enumerate(path):
            if isinstance(x, dict) and k in x:
                x = x[k]
            elif isinstance(x, list) and isinstance(k, int) and 0 <= k < len(x):
                x = x[k]
            else:
                raise MissingKey(dotted(path[:i + 1]))
        return x

    def take(self, path, fmt):
        """Formatted text of the value at path; lists are written element by element as [a, b]."""
        x = self.node(path)
        if isinstance(x, list):
            if not x:
                self.used.add(path)
            return "[" + ", ".join(self.take(path + (i,), fmt) for i in range(len(x))) + "]"
        if isinstance(x, dict) and x:
            raise MissingKey(dotted(path) + " (expected a value, found an object)")
        self.used.add(path)
        return fmt(x)

    def f(self, *p):
        return self.take(p, full)

    def d(self, *p):
        return self.take(p, dec)

    def z(self, *p):
        return self.take(p, lambda x: dec(x, 3))

    # ---- output
    def line(self, s=""):
        self.out.append(s)

    def head(self, title, level=2):
        self.line()
        self.line("#" * level + " " + title)
        self.line()

    def table(self, columns, rows):
        self.line("| " + " | ".join(columns) + " |")
        self.line("|" + "---|" * len(columns))
        for r in rows:
            self.line("| " + " | ".join(cell(c) for c in r) + " |")

    def bullets(self, path, name):
        """A list of strings, one line each (outside tables, so that '|' stays as it is)."""
        x = self.node(path)
        if not isinstance(x, list):
            raise MissingKey(dotted(path) + " (expected a list)")
        if not x:
            self.line(f"- {name}: {self.f(*path)}")
            return
        self.line(f"- {name}:")
        for i in range(len(x)):
            self.line(f"  - {self.f(*path, i)}")

    def label(self, path, name):
        self.line(f"- {name} label: {self.f(*path, 'label')}")
        self.line(f"- {name} label_without_suffix: {self.f(*path, 'label_without_suffix')}")
        self.bullets(path + ("suffix_reasons",), f"{name} suffix_reasons")

    def est_row(self, path):
        return [self.d(*path, k) for k in EST_FIELDS]

    # ---- sections
    def meta(self):
        self.head("Meta")
        self.line(f"- utc_time: {self.f('meta', 'utc_time')}")
        self.line(f"- seed: {self.f('meta', 'seed')}")
        self.line(f"- bootstrap resamples: {self.f('meta', 'boot')}")
        self.line(f"- python: {self.f('meta', 'python')}")
        self.line(f"- numpy: {self.f('meta', 'numpy')}")
        for k in ("script", "pool", "g1b", "colmap"):
            self.line(f"- sha256 {k}: {self.f('meta', 'sha256', k)}")
        self.bullets(("meta", "argv"), "argv")

    def validity(self):
        self.head("Validity and clip counts")
        v = "validity"
        self.line(f"- valid: {self.f(v, 'valid')}")
        self.line(f"- C1 pass: {self.f(v, 'C1', 'pass')}")
        self.line(f"- C1 mean_std_dev: {self.d(v, 'C1', 'mean_std_dev')}")
        self.line(f"- C1 variance_ratio: {self.d(v, 'C1', 'variance_ratio')}")
        self.line(f"- C2 pass: {self.f(v, 'C2', 'pass')}")
        self.line()
        rows = [["A", lk, self.f(v, "C2", "complete_A", lk), self.f(v, "C2", "cells_A_per_level")] for lk in LEVELS]
        rows.append(["B", LB, self.f(v, "C2", "complete_B"), self.f(v, "C2", "cells_B")])
        self.table(["part", "level", "complete", "cells"], rows)
        self.line()
        self.line(f"- clip rows: {self.f('clips', 'rows')}")
        self.line()
        cols = ("expected", "missing", "silent", "unusable")
        keys = [("trunk", "trunk")] + [("ode", lk) for lk in LEVELS] + [("sde", LB)]
        self.table(["kind", "level", *cols],
                   [[k, lv] + [self.f("clips", "by_kind_and_level", k, lv, c) for c in cols] for k, lv in keys])

    def constants(self):
        self.head("Constants and eta")
        rows = [["eta." + k, self.f("eta", k)] for k in ("eta_star", "gain_at_eta", "target")]
        self.node(("constants",))
        rows += [["constants." + dotted(p), self.f("constants", *p)] for p, _v in leaves(self.data["constants"])]
        self.table(["name", "value"], rows)

    def flags(self):
        self.head("Flags")
        for lk in LEVELS:
            self.line(f"- A1_ODE {lk}: {self.f('flags', 'A1_ODE', lk)}")
        self.line(f"- A1_SDE: {self.f('flags', 'A1_SDE')}")
        self.line(f"- T3_VIOLATED: {self.f('flags', 'T3_VIOLATED')}")
        for w in DECISION:
            self.line(f"- Q_NOT_MONOTONE {w}: {self.f('flags', 'Q_NOT_MONOTONE', w)}")
        self.bullets(("flags", "Q_NOT_MONOTONE_where"), "Q_NOT_MONOTONE_where")
        self.bullets(("flags", "missing_intervals"), "missing_intervals")

    def comparison(self, path, name):
        """Numbers of one output of compare(): adapter share, se, VR and one row per weight."""
        self.line(f"- {name} adapter_share_above_t: {self.d(*path, 'adapter_share_above_t')}")
        self.line(f"- {name} se_G2: {self.d(*path, 'se_G2')}")
        self.line()
        self.table(["VR value", "95 % interval", "boot sd", "frac denom zero/sign change", "tag"],
                   [self.est_row(path + ("VR",))])
        self.line()
        rows = []
        for w in WEIGHTS:
            p = path + ("weights", w)
            rows.append([w, self.d(*p, "Q"), self.d(*p, "ci95"), self.d(*p, "sd_boot"), self.z(*p, "z"), self.f(*p, "tag"),
                         self.d(*p, "Qn"), self.d(*p, "Qn_ci95"), self.d(*p, "Qn_sd_boot"), self.z(*p, "zn"), self.f(*p, "Qn_tag")])
        self.table(["weight", "Q", "Q 95 % interval", "Q boot sd", "z", "Q tag",
                    "Qn", "Qn 95 % interval", "Qn boot sd", "zn", "Qn tag"], rows)

    def primary(self):
        self.head("Primary result P1 (t = 0.6)")
        self.label(("P1",), "P1")
        self.line(f"- P1 L_min: {self.d('P1', 'L_min')}")
        self.comparison(("P1",), "P1")
        self.head("P1n")
        self.label(("P1", "P1n"), "P1n")
        self.head("R3_CHECK")
        self.label(("P1", "R3_CHECK"), "R3_CHECK")

    def secondary(self):
        self.head("Secondary comparisons")
        for lk in ("0.4", "0.6", "0.8"):
            p = ("secondary", lk)
            self.head(f"t = {lk}", 3)
            self.line(f"- gate: {self.f(*p, 'gate')}")
            self.label(p, "P1 rule")
            self.label(p + ("P1n",), "P1n rule")
            self.comparison(p, f"t = {lk}")

    def p2(self):
        self.head("P2 comparisons")
        rows = []
        for lk in LEVELS:
            groups = [("upper", "r2_upper"), ("lower_reward", "r2_lower")]
            if lk == LB:
                groups.append(("lower_om4_reward", "r2_lower_om4"))
            for name, const in groups:
                for m in sorted(self.node(("constants", const))):
                    if lk in self.node(("constants", const, m)):
                        rows.append([lk, name, m, self.d("P2", lk, name, m, "bound"), self.f("P2", lk, name, m, "label")])
        self.table(["level", "comparison", "bound name", "bound", "label"], rows)
        self.line()
        self.line(f"- T4 {LB}: {self.f('P2', LB, 'T4')}")
        self.line()
        rows = [[lk, "R2_lo"] + self.est_row(("P2", lk, "R2_lo")) for lk in LEVELS]
        rows += [[LB, f"{name}.{k}"] + self.est_row(("P2", LB, name, k))
                 for name in ("reward", "om4_reward") for k in ("R2_ex", "R2_tr", "R2_br")]
        self.table(["level", "statistic", "value", "95 % interval", "boot sd", "frac denom zero/sign change", "tag"], rows)

    def estimates(self):
        self.head("Per-level estimates")
        cols = ["statistic", "weight", "value", "95 % interval", "boot sd", "frac denom zero/sign change", "tag"]

        def row(stat, weight=None, level=None):
            key = "|".join(x for x in (stat, weight, level) if x is not None)
            return [stat, weight or "-"] + self.est_row(("estimates", key))

        for lk in LEVELS:
            self.head(f"t = {lk}", 3)
            rows = [row(s, w, lk) for s in ("Q_r", "Qhat_r", "Qn_r", "Q_c", "Qhat_c") for w in WEIGHTS]
            rows += [row(s, level=lk) for s in ("VR", "VRhat", "rho_r", "R2_lo", "d_ode", "d_ode_centroid_hz", "K_hi", "K_lo")]
            if lk == LB:
                rows += [row(f"{s}_{q}", level=lk) for q in ("r", "c", "o")
                         for s in ("R2_br", "R2_tr", "R2_ex", "R2_cov", "D", "d_sde", "TVR")]
                rows += [row(s, level=lk) for s in ("T3", "T4", "branch_slope_hz_per_m3", "branch_slope_rel")]
            self.table(cols, rows)
        self.head("Not tied to one level", 3)
        rows = [row(s, w) for s in ("DQ_hi", "DQ_lo") for w in DECISION]
        rows += [row(s) for s in ("C1_mean", "C1_var", "pool_slope_hz_per_m3")]
        self.table(cols, rows)

    def centroid(self):
        self.head("Centroid block")
        x = self.node(("secondary_centroid",))
        if not isinstance(x, list) or len(x) < 4:
            raise MissingKey(f"secondary_centroid.{len(x) if isinstance(x, list) else 0}")
        rows = []
        for i in range(len(x)):
            p = ("secondary_centroid", i)
            rows.append([self.f(*p, "gate"), self.f(*p, "level"), self.d(*p, "Q_c"), self.d(*p, "ci95"), self.d(*p, "sd_boot"),
                         self.f(*p, "tag"), self.d(*p, "adapter_share_above_t"), self.d(*p, "se_G2"), self.z(*p, "z"),
                         self.f(*p, "label")])
        self.table(["gate", "level", "Q_c", "95 % interval", "boot sd", "tag", "adapter share above t", "se_G2", "z", "label"], rows)

    def verdict(self):
        self.head("Verdict")
        self.line(f"- verdict: {self.f('verdict')}")

    def other(self):
        rows = [[esc(dotted(p)), full(v)] for p, v in leaves(self.data) if p not in self.used]
        self.head("Other fields")
        if rows:
            self.table(["key path", "value"], rows)
        else:
            self.line("none")


def render(data):
    if not isinstance(data, dict):
        raise MissingKey("(top level is not an object)")
    r = Report(data)
    r.line(HEADER)
    for section in (r.meta, r.validity, r.constants, r.flags, r.primary, r.secondary, r.p2, r.estimates, r.centroid,
                    r.verdict, r.other):
        section()
    return "\n".join(r.out) + "\n"


def main(argv):
    if len(argv) != 1:
        print("usage: python g1b_render.py <path to g1b_result.json>", file=sys.stderr)
        return 2
    try:
        with open(argv[0], encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as err:
        print(esc(f"INPUT ERROR: {type(err).__name__}: {err}"), file=sys.stderr)
        return 2
    try:
        text = render(data)
    except MissingKey as err:
        print(esc(f"MISSING KEY: {err}"), file=sys.stderr)
        return 1
    except TypeError as err:                                # a value of the wrong type where an object is expected
        print(esc(f"BAD STRUCTURE: {err}"), file=sys.stderr)
        return 1
    sys.stdout.buffer.write(text.encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
