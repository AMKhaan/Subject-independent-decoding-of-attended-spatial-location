"""
Supplementary figures S1 to S6, redrawn at press quality.

Why this exists
---------------
paper_figures.py draws the seven main figures and S7 itself, at 300 dpi with a vector
PDF beside each one, and simply COPIES S1 to S6 out of plots/. Those six were drawn by
the diagnostic scripts for reading on screen: 150 dpi, no PDF, and a house style of
their own. This script redraws the same six from the same inputs, in the main-figure
style, and writes both formats.

Nothing is retyped. S2, S4, S5 and S6 are rebuilt here from the logs and JSON their
originals parsed, using the parsers in plot_diagnostics.py, so a value drawn here
cannot drift from the one in results/. S1 and S3 read the dataset and the derived
tensors rather than a log, so those two scripts are re-run and their figure captured,
which also refreshes their own logs under results/.

  S1  probe geometry, index matching against position matching   check_montage.py
  S2  recovering the two STG channels, 28 against 30 channels    decode logs
  S3  which event the official v2.0.0 onsets mark                check_onset_anchor.py
  S4  the published feature path on corrected timing             ning_decode logs
  S5  protocol ablation before and after onset correction        leakage_demo logs
  S6  ROI pooling against channel features                       roi_features.json

Outputs: manuscript_v2_jne/figures/figS<n>_<name>.{png,pdf}, and supp_figures.log
listing every value drawn with the file it came from.

Usage:  python supp_figures.py [--only S2 S5] [--out ../figures]
"""

import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.environ.get("FNIRS_ANALYSIS",
                          os.path.normpath(os.path.join(HERE, "..", "..", "Code", "analysis")))
sys.path.insert(0, ANALYSIS)

import layout                                                    # noqa: E402
import plot_diagnostics as pdg                                   # noqa: E402

V2 = layout.derived("ds004830", "v2")
LOGS = os.path.join(ANALYSIS, "logs")
C_BLUE, C_RED, C_GREEN, C_GREY = "#1f5fa8", "#c0502a", "#2a9d5c", "#9a9a9a"

# internal task keys read as words on the figures, in the wording the captions use
TASK = {"3class": "three classes", "2class": "two classes", "lateral": "left against right"}


def short_model(name):
    """Model names as the axes carry them: the regulariser is in the caption."""
    return (name.split(" (")[0].replace("Random Forest", "RF").replace("Logistic", "LR"))

NAMES = {"S1": "figS1_montage", "S2": "figS2_stg_channels", "S3": "figS3_onset_anchor",
         "S4": "figS4_ning_pipeline", "S5": "figS5_protocol_ablation",
         "S6": "figS6_roi_features"}


class Log:
    def __init__(self, path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, *parts):
        s = " ".join(str(p) for p in parts)
        print(s, flush=True)
        self.fh.write(s + "\n")
        self.fh.flush()


def setup():
    """The main-figure style, so the supplement matches the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    return plt


# The IOP text block is 153 mm wide, and every figure is included at \textwidth (Fig. 5 at
# 0.75\textwidth). Matplotlib font sizes are absolute points, so a canvas wider than the
# printed width shrinks the lettering: a 9 pt label on a 9 in canvas lands at 6 pt on the
# page. fit() rescales the canvas to the width it is printed at, keeping the aspect ratio,
# so the sizes set in setup() are the sizes the reader sees (IOP asks for 8-12 pt).
TEXT_W = 6.02                                      # 153 mm in inches


def fit(fig, frac=1.0, relayout=True):
    target = TEXT_W * frac
    w, h = fig.get_size_inches()
    fig.set_size_inches(target, h * target / w)
    for _ in range(4):                             # savefig crops tight, and text drawn
        if relayout:                               # each panel reserved its margins at the
            fig.tight_layout()                     # design width, and the text is absolute
        fig.canvas.draw()                          # points, so reserve them again here
        bb = fig.get_tightbbox(fig.canvas.get_renderer())   # close the gap iteratively
        err = bb.width - target
        w, h = fig.get_size_inches()
        if abs(err) < 0.01 or w - err < 0.7 * target:
            break
        fig.set_size_inches(w - err, h * (w - err) / w)
    return fig


def save(fig, out, name, log, frac=1.0, relayout=True):
    fit(fig, frac, relayout)
    for ext in ("png", "pdf"):
        # pad_inches defaults to 0.1, which would add 5 mm to a canvas fit() has just
        # sized to the 153 mm text block, shrinking every label by 3% on the page
        fig.savefig(os.path.join(out, name + "." + ext), dpi=300, bbox_inches="tight",
                    pad_inches=0.01)
    log("  -> " + name + ".png / .pdf\n")


def letter(ax, s):
    ax.text(-0.14, 1.06, "(" + s.lower() + ")", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom")


def src(log, *paths):
    for p in paths:
        log("  source: " + layout.rel(p))


# ------------------------------------------------------------------ S5  ablation
def figS5(plt, out, log):
    old_p = os.path.join(LOGS, "leakage+decode-3class+decode-lateral.log")
    new_p = layout.result(V2, "leakage_demo", ".log")
    old, new = pdg.parse_ablation(old_p), pdg.parse_ablation(new_p)
    log("Fig S5  protocol ablation before and after onset correction")
    src(log, old_p, new_p)
    for t in "ABCD":
        log(f"  {t}  {old[t][0]:<44} misaligned {old[t][1] * 100:6.2f}%   "
            f"corrected {new[t][1] * 100:6.2f}%")

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x, w = np.arange(4), 0.38
    # hatch on the corrected bars: the pair is read by colour otherwise, and the journal asks
    # for a second carrier
    for off, data, lab, col, hat in (
            (-w / 2, old, "misaligned onsets (v1 reconstruction)", C_GREY, ""),
            (w / 2, new, "corrected onsets (v2.0.0 events)", C_BLUE, "///")):
        v = [data[t][1] * 100 for t in "ABCD"]
        bars = ax.bar(x + off, v, w, color=col, label=lab, hatch=hat, edgecolor="white", lw=0)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}", ha="center",
                    fontsize=8)
    ax.axhline(100 / 3, color="k", ls="--", lw=1)
    # past the last bar, in margin bought for it: inside the axes the label sat either on
    # the hatched D bar or on top of the value printed over bar A
    ax.set_xlim(-0.6, 3.95)
    ax.text(3.5, 100 / 3 + 0.9, "chance", ha="left", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["A  leave-one-\nsubject-out", "B  random split\nover trials",
                        "C  random split\nover windows", "D  channel-as-sample\n(label bug)"],
                       fontsize=8)
    ax.set_ylabel("3-class accuracy (%), all trials")
    ax.set_ylim(0, 90)
    d_old = (old["D"][1] - old["A"][1]) * 100
    d_new = (new["D"][1] - new["A"][1]) * 100
    ax.set_title("Protocol ablation before and after onset correction\ninflation of D over A: "
                 f"{d_old:+.1f} to {d_new:+.1f} percentage points, so D is onset-independent",
                 fontsize=9)
    ax.legend(frameon=False, loc="upper left")
    log(f"  inflation of D over A: {d_old:+.2f} points misaligned, "
        f"{d_new:+.2f} points corrected")
    fig.tight_layout()
    save(fig, out, NAMES["S5"], log)


# ------------------------------------------------------------------ S6  ROI features
def figS6(plt, out, log):
    p = layout.result(V2, "roi_features", ".json")
    S = json.load(open(p, encoding="utf-8"))
    log("Fig S6  ROI pooling against channel features")
    src(log, p)

    # fit() prints this at 153 mm, so a 4.2 in design lands 60 mm tall on the page: the
    # canvas carries the printed aspect instead, and fit() only scales it
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.1))
    for k, (ax, task) in enumerate(zip(axes, ("3class", "lateral"))):
        chance = 100 / 3 if task == "3class" else 50
        keys = list(S[task])
        labels, ch, ro = [], [], []
        for key in keys:
            d = S[task][key]
            c, r = np.array(d["channel (336)"]), np.array(d["ROI (48)"])
            proto, model = key.split("|")
            labels.append(proto.replace("loso", "LOSO") + ", " + short_model(model))
            ch.append(c)
            ro.append(r)
            log(f"  {task:<8}{key:<30} channel {c.mean() * 100:6.2f}%  ROI "
                f"{r.mean() * 100:6.2f}%  diff {(r - c).mean() * 100:+6.2f}")
        x = np.arange(len(keys))
        ax.bar(x - 0.2, [c.mean() * 100 for c in ch], 0.4, color=C_BLUE,
               label="28 channels (336 features)")
        # hatch on the ROI bars: blue against green separates by colour alone otherwise
        ax.bar(x + 0.2, [r.mean() * 100 for r in ro], 0.4, color=C_GREEN, hatch="///",
               edgecolor="white", lw=0, label="4 ROIs (48 features)")
        # m9: one line per subject, from their channel accuracy to their ROI accuracy.
        # At lw 0.4 / alpha 0.25 these vanished at print size; darker and thicker now,
        # and labelled once so the legend says what they are
        for i, (c, r) in enumerate(zip(ch, ro)):
            for j, (a, b) in enumerate(zip(c, r)):
                ax.plot([i - 0.2, i + 0.2], [a * 100, b * 100], color="#333333",
                        lw=0.8, alpha=0.55, zorder=3,
                        label="one subject" if (i == 0 and j == 0) else None)
        ax.axhline(chance, color="k", ls="--", lw=1)
        ax.set_xticks(x)
        # rotated: eight groups across a 76 mm panel leave 9 mm each, which is narrower
        # than these labels can be set at the 8 pt the journal asks for
        ax.set_xticklabels(labels, fontsize=8, rotation=60, ha="right")
        ax.set_ylabel(("3-class" if task == "3class" else "2-class")
                      + " accuracy (%), correct trials")
        # above the axes, stacked: inside, the entries sit over the bars whichever
        # corner is used, and side by side they are wider than the 76 mm panel
        ax.legend(frameon=False, fontsize=8, ncol=1, loc="lower left",
                  bbox_to_anchor=(-0.02, 1.0))
        letter(ax, "ab"[k])
    fig.tight_layout()
    save(fig, out, NAMES["S6"], log)


# ------------------------------------------------------------ S2  28 against 30 channels
def figS2(plt, out, log):
    p28, p30 = pdg.DECODE("v2", "3class"), pdg.DECODE("v2_30ch", "3class")
    a, b = pdg.parse_decode(p28), pdg.parse_decode(p30)
    log("Fig S2  recovering the two STG channels")
    src(log, p28, p30)
    for proto in ("within", "loso"):
        for m in a[proto]:
            log(f"  {proto:<7}{m:<20} 28ch {a[proto][m] * 100:6.2f}%   "
                f"30ch {b[proto][m] * 100:6.2f}%   diff {(b[proto][m] - a[proto][m]) * 100:+.2f}")
    log(f"  permutation (best model): 28ch {a['p']}  30ch {b['p']}")
    if not a["subjects"] or not b["subjects"]:
        raise ValueError("per-subject table not parsed; check the decode log format")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.1))
    ax = axes[0]
    models = list(a["within"])
    x = np.arange(len(models))
    for j, proto in enumerate(("within", "loso")):
        shown = "within" if proto == "within" else "LOSO"     # panel (b) says LOSO too
        ax.bar(x + (j * 2 - 1.5) * 0.2, [a[proto][m] * 100 for m in models], 0.2,
               color=[C_BLUE, C_RED][j], alpha=0.5, label=shown + ", 28 ch")
        ax.bar(x + (j * 2 - 0.5) * 0.2, [b[proto][m] * 100 for m in models], 0.2,
               color=[C_BLUE, C_RED][j], label=shown + ", 30 ch (+STG)")
    ax.axhline(100 / 3, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([short_model(m) for m in models], fontsize=8)
    ax.set_ylabel("3-class accuracy (%), correct trials")
    ax.set_title("Group mean by model", fontsize=8.5)
    ax.set_ylim(0, 95)                            # headroom for the four legend entries
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
    letter(ax, "a")

    ax = axes[1]
    s28 = {s: (w, l) for s, w, l in a["subjects"]}
    s30 = {s: (w, l) for s, w, l in b["subjects"]}
    for s in s28:
        log(f"  {s}  within {s28[s][0] * 100:6.2f} -> {s30[s][0] * 100:6.2f}   "
            f"LOSO {s28[s][1] * 100:6.2f} -> {s30[s][1] * 100:6.2f}")
        ax.plot([0, 1], [s28[s][0] * 100, s30[s][0] * 100], "o-", color=C_BLUE, alpha=0.5, ms=3)
        ax.plot([2, 3], [s28[s][1] * 100, s30[s][1] * 100], "o-", color=C_RED, alpha=0.5, ms=3)
    ax.axhline(100 / 3, color="k", ls="--", lw=1)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["within\n28", "within\n30", "LOSO\n28", "LOSO\n30"], fontsize=8)
    ax.set_ylabel("3-class accuracy (%), correct trials")
    ax.set_title("Per subject, best model of each run\n"
                 f"within: 28 = {short_model(a['p']['within'][0])}, "
                 f"30 = {short_model(b['p']['within'][0])}\n"
                 f"LOSO: 28 = {short_model(a['p']['loso'][0])}, "
                 f"30 = {short_model(b['p']['loso'][0])}",
                 fontsize=8.5)
    letter(ax, "b")
    # no suptitle: the caption already names the two channel sets, and across 153 mm the
    # line ran through both panel titles
    fig.tight_layout()
    save(fig, out, NAMES["S2"], log)


# ------------------------------------------------------------------ S4  Ning pipeline
def figS4(plt, out, log):
    import compare_ning
    from scipy import stats
    log("Fig S4  the published feature path on corrected timing")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 6.3))
    for k, (ax, task, col, ref) in enumerate(((axes[0], "3class", 1, 49.4),
                                              (axes[1], "2class", 0, 78.3))):
        chance = 100 / 3 if task == "3class" else 50
        inc = sorted(key for key in compare_ning.NING
                     if key not in compare_ning.NING_EXCLUDED)
        theirs = np.array([compare_ning.NING[key][col] for key in inc], float)
        for anchor, c in (("movie", C_BLUE), ("cue", C_RED)):
            p = layout.result(layout.derived("ds004830", "ning_v2_" + anchor), "ning_decode",
                              ".log", task)
            wins, subs, mean = pdg.parse_ning(p)
            if mean is None:
                raise FileNotFoundError(p)
            lab = ("onset = movie (official - 3.19 s)" if anchor == "movie"
                   else "onset = cue (official)")
            ax.plot(wins, mean, "o-", color=c, ms=4, label=lab)
            ours5 = np.array([subs["sub-" + key][0][wins.index(5.0)] for key in inc])
            rho, prho = stats.spearmanr(ours5, theirs)
            w = stats.wilcoxon(ours5, theirs).pvalue
            log("  " + task + " anchor=" + anchor)
            src(log, p)
            log("    included mean by window: " + ", ".join(f"{u:g}s {v:.1f}"
                                                            for u, v in zip(wins, mean)))
            log(f"    5 s window, their 11 subjects: ours {ours5.mean():.2f}% against theirs "
                f"{theirs.mean():.2f}%  (diff {ours5.mean() - theirs.mean():+.2f}, Wilcoxon "
                f"p = {w:.4f}; per-subject Spearman rho {rho:+.3f}, p = {prho:.4f})")
        ax.plot([5.0], [ref], "*", color="k", ms=13, label=f"published value ({ref}%)")
        ax.axhline(chance, color="k", ls="--", lw=1)
        ax.set_xlabel("cumulative window length (s)")
        ax.set_ylabel("accuracy (%), their 11 subjects")
        # the feature path is named in the caption: spelled out here, the title spanned
        # both panels
        ax.set_title(TASK[task] + ", published pipeline\non corrected v2.0.0 timing",
                     fontsize=8.5)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
        letter(ax, "ab"[k])
    fig.tight_layout()
    save(fig, out, NAMES["S4"], log)


# ------------------------------------------------------- S1 and S3, re-run and captured
def fix_montage(fig):
    """S1: a screen-width title and a legend that lands on the lower probe row."""
    ax = fig.axes[0]
    # set on one line, this title is wider than the text block whatever the canvas is,
    # which is what stopped fit() from bringing the figure down to 153 mm
    ax.set_title("ds004830 probe, Experiment12, standard numbering\n"
                 "28 channels shared by index, 30 by position")
    for t in ax.texts:                             # the source labels are drawn at 7 pt
        t.set_fontsize(8)
    h, lab = ax.get_legend_handles_labels()
    lab = [t.replace("dropped by index matching", "dropped by index") for t in lab]
    # under the axes: every corner inside them is taken by a probe cluster
    ax.legend(h, lab, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              frameon=False)


def fix_anchor(fig):
    """S3: two panels across 153 mm, where this was drawn as one 267 mm screen figure."""
    fig.set_size_inches(10.5, 6.6)                 # the printed aspect, not the screen one
    a, b = fig.axes[0], fig.axes[1]
    a.set_title("Response latency\n(grey = subjects)", fontsize=8.5)
    b.set_title("Inter-onset interval agreement\n(lower = match)", fontsize=8.5)
    # the parenthetical on the middle entry ran the legend past the panel into (b)
    h, lab = a.get_legend_handles_labels()
    lab = [t.split(" (cue at")[0] for t in lab]
    a.legend(h, lab, fontsize=8, loc="lower left", frameon=False)
    letter(a, "a")                                 # the other supplements carry letters
    letter(b, "b")


def rerun(plt, out, module, name, log, argv=(), fontscale=1.0, fixup=None):
    """Run a diagnostic script's main() and catch its figure at press quality.

    S1 reads the Homer SD geometry of every subject and S3 reads the derived tensors, so
    neither can be rebuilt from a log. Re-running is therefore the honest way to get the
    same figure at 300 dpi, and it refreshes the script's own log under results/.
    """
    from matplotlib.figure import Figure
    original, seen = Figure.savefig, []

    def patched(self, fname, *a, **kw):
        kw.pop("dpi", None)
        kw.pop("bbox_inches", None)
        if fixup is not None:        # these two are laid out for a 150 dpi screen figure;
            fixup(self)              # the hook restyles them without editing their script
        fit(self)
        for ext in ("png", "pdf"):
            original(self, os.path.join(out, name + "." + ext), dpi=300,
                     bbox_inches="tight", pad_inches=0.01, **kw)
        seen.append(fname)

    # fontscale enlarges every rcParam size together, for a figure whose drawn width
    # cannot follow the canvas and so prints below the 8-12 pt the journal asks for.
    keys = ("font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize",
            "xtick.labelsize", "ytick.labelsize")
    scaled = {k: plt.rcParams[k] * fontscale for k in keys}

    log(module + ": re-running to capture its figure")
    saved_argv = sys.argv[:]
    Figure.savefig = patched
    try:
        sys.argv = [module + ".py", *argv]
        with plt.rc_context(scaled):
            importlib.import_module(module).main()
    finally:
        Figure.savefig = original
        sys.argv = saved_argv
    if len(seen) != 1:
        raise RuntimeError(f"{module} saved {len(seen)} figures, expected 1")
    log("  -> " + name + ".png / .pdf\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(NAMES))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "figures"))
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    plt = setup()
    log = Log(os.path.join(out, "supp_figures.log"))
    log("supplementary figures -> " + out)
    log("analysis tree: " + ANALYSIS + "\n")
    todo = {"S1": lambda: rerun(plt, out, "check_montage", NAMES["S1"], log,
                                fixup=fix_montage),
            "S2": lambda: figS2(plt, out, log),
            "S3": lambda: rerun(plt, out, "check_onset_anchor", NAMES["S3"], log,
                                fixup=fix_anchor),
            "S4": lambda: figS4(plt, out, log),
            "S5": lambda: figS5(plt, out, log),
            "S6": lambda: figS6(plt, out, log)}
    for key in args.only:
        todo[key]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
