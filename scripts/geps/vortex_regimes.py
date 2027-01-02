#!/usr/bin/env python3
"""The run's weather regimes, split by what each member's polar vortex does.

  members   the run's 21 members in the order every product reads them from the Datamart files (control, then 1-20):
            their regime by day (regimes_members.json), their 10 hPa zonal wind at 60N (the vortex series) and their
            RMM track (geps_rmm.json)
  groups    the members whose 10 hPa wind at 60N turns easterly at some lead of the run, and the others
  test      per week and regime, the difference between the groups' mean share of days in the regime, against the
            same difference with the members dealt to the groups at random (PERMS draws), Benjamini-Hochberg at Q
            over every week, regime and sector of the run in which the members differ at all
  outputs   assets/geps: geps_regimes_{ea,na}_ssw.webp; state/vortex_regimes/<cycle>.json, every member's reversal
            day, lowest wind, regimes and RMM, kept run after run for a test over many runs

A sector with fewer than MIN_GROUP members in either group gets a note in place of the bars. When no difference is
kept the figure names the largest one and its own p value, so that a visible gap between the bars is not left
unexplained.

GEFS and AIFS-SUBS: the same figure from the files their own jobs write (--model, --members, --vortex: the member
regimes, and {"init", "u6010": [member][day]} with day 1 first), members in one order in both.

    python vortex_regimes.py --cycle 20261221
    python vortex_regimes.py --cycle 20261221 --model gefs --members assets/gefs/data/gefs_regimes_members.json \
        --vortex assets/gefs/data/gefs_vortex_members.json --out assets/gefs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths

sys.path.insert(0, str(paths.REPO / "scripts" / "regimes"))
sys.path.insert(0, str(paths.REPO / "scripts" / "lib"))
import regime_core as RC

SITE = paths.SITE_ASSETS
SERIES = Path(os.environ.get("STRAT_SERIES_DIR", paths.STATE / "strat_series"))
KEPT = paths.STATE / "vortex_regimes"
MIN_GROUP, PERMS, Q = 4, 5000, 0.1
WEEKS = RC.LONG_WEEKS  # past day 35: AIFS-SUBS only; a run's last, short span is still a column
NAME = {"geps": "GEPS", "gefs": "GEFS", "aifssubs": "AIFS-SUBS"}
NONE_COLOR = "#c9c6bf"


def load(cycle: str):
    """-> (members record, u[lead, member], rmm1[lead, member] or None, rmm2) or None when a piece is missing."""
    series, members = SERIES / f"strat_nh_{cycle}00.json", SITE / "regimes_members.json"
    if not (series.exists() and members.exists()):
        return None
    mem = json.loads(members.read_text())
    if mem["init"].replace("-", "") != cycle:
        return None
    u = np.array(json.loads(series.read_text())["panels"]["u6010"]["members"], float)
    track = SITE / "data" / "geps_rmm.json"
    rmm = json.loads(track.read_text()) if track.exists() else {}
    same = rmm.get("init", "")[:10].replace("-", "") == cycle
    return mem, u, *((np.array(rmm["m1"], float).T, np.array(rmm["m2"], float).T) if same else (None, None))


def load_files(cycle: str, members: Path, vortex: Path):
    """The same pieces from another model's files: -> (members record, u[day, member], first lead's day number)."""
    if not (members.exists() and vortex.exists()):
        return None
    mem, vx = json.loads(members.read_text()), json.loads(vortex.read_text())
    if mem["init"].replace("-", "") != cycle or vx["init"].replace("-", "")[:8] != cycle:
        return None
    return mem, np.array(vx["u6010"], float).T


def shares(fam: np.ndarray, n_fam: int) -> np.ndarray:
    """fam (days, members) family slots -> (weeks, families + 1, members): each member's share of the week's days."""
    out = []
    for w0, w1 in WEEKS:
        days = fam[w0 - 1 : w1]
        out.append(np.stack([(days == f).mean(0) for f in range(n_fam + 1)]) if len(days) else None)
    return np.stack([x for x in out if x is not None])


def tested(share: np.ndarray, turned: np.ndarray, rng) -> np.ndarray:
    """p (weeks, families) of the groups' difference in mean share, two-sided, members dealt at random."""
    diff = lambda g: share[..., g].mean(-1) - share[..., ~g].mean(-1)  # noqa: E731
    seen = np.abs(diff(turned))
    beyond = np.zeros_like(seen)
    for _ in range(PERMS):
        beyond += np.abs(diff(rng.permutation(turned))) >= seen - 1e-12
    return (beyond + 1) / (PERMS + 1)


def kept_at(p: np.ndarray, q: float, live: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg over the values of p where `live`: true where the difference is kept. A week and regime
    in which every member has the same share (the first weeks, when one regime holds in all of them) cannot differ
    between any two groups, so it is not one of the tests."""
    flat = np.sort(p[live])
    passing = flat[flat <= q * np.arange(1, flat.size + 1) / flat.size]
    return live & (p <= (passing.max() if passing.size else -1.0))


def largest(sk: str, ref, share, turned, p) -> str:
    """The widest gap between the groups and its own p value, in words."""
    gap = share[..., turned].mean(-1) - share[..., ~turned].mean(-1)  # (weeks, families)
    w, f = np.unravel_index(np.abs(gap).argmax(), gap.shape)
    name = ref.family_name(sk, f) if f < len(RC.FAMILIES[sk]) else "no regime"
    a, b = 100 * share[w, f, turned].mean(), 100 * share[w, f, ~turned].mean()
    span = f"week {w + 1}" if WEEKS[w][1] - WEEKS[w][0] == 6 else f"days {WEEKS[w][0]}–{WEEKS[w][1]}"
    return f"{name} in {span}, {a:.0f} against {b:.0f} % (p = {p[w, f]:.3f} on its own)"


def figure(
    sk: str, ref, cycle: str, share, turned, first, keep, out: Path, model: str = "GEPS", wide: str = ""
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    fams = RC.FAMILIES[sk]
    names = [ref.family_name(sk, f) for f in range(len(fams))] + ["no regime"]
    colors = [f["color"] for f in fams] + [NONE_COLOR]
    order = [len(fams), *range(len(fams))]  # "no regime" at the bottom, as on the forecast chart
    n_turn, n_rest = int(turned.sum()), int((~turned).sum())
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    fig.subplots_adjust(left=0.07, right=0.76, top=0.79, bottom=0.12)
    if min(n_turn, n_rest) < MIN_GROUP:
        ax.axis("off")
        few = (
            f"{n_turn} of the {turned.size} members turn the zonal-mean zonal wind at 60°N, 10 hPa easterly in this run"
        )
        ax.text(
            0.5,
            0.5,
            f"{few}:\ntoo few on one side to compare their regimes",
            ha="center",
            va="center",
            fontsize=13,
            transform=ax.transAxes,
        )
    else:
        for w in range(share.shape[0]):
            for x, g in ((w - 0.2, turned), (w + 0.2, ~turned)):
                base = 0.0
                for f in order:
                    v = 100 * share[w, f, g].mean()
                    edge = (
                        dict(edgecolor=house.INK, linewidth=1.8)
                        if keep[w, f]
                        else dict(edgecolor="white", linewidth=0.6)
                    )
                    ax.bar(x, v, 0.36, bottom=base, color=colors[f], zorder=3 if keep[w, f] else 2, **edge)
                    if v >= 9:
                        ax.text(
                            x,
                            base + v / 2,
                            f"{v:.0f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="white" if f < len(fams) else house.INK,
                        )
                    base += v
            ax.text(w - 0.2, 101.5, "turns", ha="center", fontsize=9, color=house.INK2)
            ax.text(w + 0.2, 101.5, "holds", ha="center", fontsize=9, color=house.INK2)
        ax.set_xticks(
            range(share.shape[0]),
            [
                f"{f'Week {w + 1}' if b - a == 6 else 'Last days'}\ndays {a}–{b}"
                for w, (a, b) in enumerate(WEEKS[: share.shape[0]])
            ],
        )
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("% of the group's member-days")
        ax.spines[["top", "right"]].set_visible(False)
        shown = [f for f in reversed(order) if share[:, f].any()]
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in shown]
        fig.legend(
            handles,
            [names[f] for f in shown],
            loc="center left",
            bbox_to_anchor=(0.77, 0.5),
            frameon=False,
            fontsize=10,
        )
    init = RC.parse_date(cycle)
    fig.text(
        0.02,
        0.955,
        f"{RC.SECTORS[sk]['label']} regimes by what the polar vortex does — {model}, init {init:%Y-%m-%d} 00Z",
        fontsize=13.5,
        fontweight="semibold",
    )
    when = f", first on days {int(first[turned].min())}–{int(first[turned].max())}" if n_turn else ""
    found = (
        "Outlined: the two groups differ beyond chance."
        if keep.any()
        else f"Widest gap: {wide}; no gap passes the test over every week and regime (false discovery rate 10 %)."
        if wide
        else ""
    )
    fig.text(
        0.02,
        0.928,
        "\n".join(
            textwrap.wrap(
                f"Left bars: the {n_turn} members whose zonal-mean zonal wind at 60°N, 10 hPa turns easterly in the run{when}. Right "
                f"bars: the {n_rest} that keep westerlies. {found}",
                150,
            )
        ),
        va="top",
        fontsize=10,
        color=house.INK2,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", required=True)
    ap.add_argument("--model", default="geps", choices=tuple(NAME))
    ap.add_argument("--members", help="another model's member regimes (regime_core.members_record)")
    ap.add_argument("--vortex", help="another model's members' zonal-mean zonal wind at 60N, 10 hPa, day 1 first")
    ap.add_argument("--out", help="another model's figure directory")
    a = ap.parse_args()
    own = a.model == "geps"
    got = load(a.cycle) if own else load_files(a.cycle, Path(a.members), Path(a.vortex))
    if got is None:
        print("  no vortex series or member regimes for this cycle")
        return 1
    mem, u, r1, r2 = got if own else (*got, None, None)
    ref = RC.Ref()
    days = [RC.parse_date(d) for d in mem["valid"]]
    turned = (u < 0).any(0)
    # the GEPS series starts at the analysis, so its index is the day; the other models' at day 1
    first = np.where(turned, (u < 0).argmax(0) + (0 if own else 1), -1)
    site = SITE if own else Path(a.out)
    rng = np.random.default_rng(int(a.cycle))
    fam, share, p = {}, {}, {}
    for sk in RC.SECTORS:
        fam[sk] = RC.family_of_labels(ref, sk, np.array(mem["sectors"][sk]["lab"]), days)
        share[sk] = shares(fam[sk], len(RC.FAMILIES[sk]))
        both = min(turned.sum(), (~turned).sum()) >= MIN_GROUP
        p[sk] = tested(share[sk], turned, rng) if both else np.ones(share[sk].shape[:2])
    live = np.concatenate([(np.ptp(share[sk], axis=-1) > 0).ravel() for sk in RC.SECTORS])
    keep = kept_at(np.concatenate([p[sk].ravel() for sk in RC.SECTORS]), Q, live)
    at = 0
    for sk in RC.SECTORS:
        k = keep[at : at + p[sk].size].reshape(p[sk].shape)
        at += p[sk].size
        wide = largest(sk, ref, share[sk], turned, p[sk]) if both else ""
        figure(
            sk,
            ref,
            a.cycle,
            share[sk],
            turned,
            first,
            k,
            site / f"{a.model}_regimes_{sk}_ssw.webp",
            NAME[a.model],
            wide,
        )
        print(
            f"  {a.model}_regimes_{sk}_ssw.webp: {int(turned.sum())} of {turned.size} members turn, {int(k.sum())} differences kept, least p {p[sk].min():.3f}"
        )
    if not own:  # GEPS keeps every run's members for a test over many runs; the other models' jobs hold no such state
        return 0
    KEPT.mkdir(parents=True, exist_ok=True)
    record = {
        "cycle": a.cycle,
        "first_easterly_day": first.tolist(),
        "lowest_u6010": np.round(u.min(0), 2).tolist(),
        "family": {sk: fam[sk].tolist() for sk in RC.SECTORS},
        "families": {sk: [f["key"] for f in RC.FAMILIES[sk]] + ["none"] for sk in RC.SECTORS},
        "rmm1": None if r1 is None else np.round(r1, 3).tolist(),
        "rmm2": None if r2 is None else np.round(r2, 3).tolist(),
    }
    (KEPT / f"{a.cycle}.json").write_text(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
