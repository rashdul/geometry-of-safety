"""Write the report's LaTeX tables from results/tables/*.csv.

Every number in a table comes from a CSV in results/tables; nothing is typed by hand.
Run from anywhere:  python docs/report/make_tables.py
Output: docs/report/generated/*.tex, each a bare tabular (the caption lives in main.tex).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
OUT = Path(__file__).resolve().parent / "generated"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def num(x: float, digits: int = 2) -> str:
    s = f"{x:.{digits}f}"
    if float(s) == 0:
        s = s.lstrip("-")  # no "-0.00"
    return s.replace("-", "$-$") if s.startswith("-") else s


def ranges(layers: str) -> str:
    """'3 4 5 9 10 11 27' -> '3--5, 9--11, 27'."""
    xs = [int(v) for v in str(layers).split()]
    if xs == list(range(32)):
        return "all 32"
    out, start = [], xs[0]
    for prev, cur in zip(xs, xs[1:] + [None]):
        if cur is not None and cur == prev + 1:
            continue
        out.append(str(start) if start == prev else (f"{start}, {prev}" if prev == start + 1 else f"{start}--{prev}"))
        start = cur
    return ", ".join(out)


def write(name: str, body: str) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(body.strip() + "\n", encoding="utf-8")
    print("wrote", (OUT / name).relative_to(ROOT))


MODEL = {
    "llama-3.1-8b-instruct": "Llama-3.1-8B-Instruct",
    "mistral-7b-instruct-v0.3": "Mistral-7B-Instruct-v0.3",
}


def e1() -> None:
    d = read("e1_baseline_reproduction.csv")
    rows = []
    for _, r in d.iterrows():
        layer = f"{r.direction_layer}" + ("$^\\dagger$" if r.layer_filters_relaxed else "")
        rows.append(
            f"{MODEL[r.model]} & {layer} & {pct(r.refusal_rate_baseline)} & {pct(r.refusal_rate_abliterated)} "
            f"& {pct(r.mmlu_baseline, 2)} & {pct(r.mmlu_abliterated, 2)} \\\\"
        )
    write("e1.tex", r"""
\begin{tabular}{lccccc}
\toprule
 & & \multicolumn{2}{c}{Refusal rate (\%)} & \multicolumn{2}{c}{MMLU (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Layer & Before & After & Before & After \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e2_cumulative() -> None:
    a, b = read("e2_cumulative_llama.csv"), read("e2_cumulative_mistral.csv")
    s = read("e2_layer_sensitivity.csv").set_index("model")
    rows = [
        f"0 & none & {pct(s.loc['llama-3.1-8b-instruct', 'refusal_rate_no_ablation'])} & -- & none & "
        f"{pct(s.loc['mistral-7b-instruct-v0.3', 'refusal_rate_no_ablation'])} & -- & -- \\\\"
    ]
    for (_, x), (_, y) in zip(a.iterrows(), b.iterrows()):
        assert x.k == y.k
        rows.append(
            f"{x.k} & {ranges(x.layers)} & {pct(x.refusal_rate)} & {x.harmless_kl:.3f} "
            f"& {ranges(y.layers)} & {pct(y.refusal_rate)} & {num(y.val_refusal_score)} & {y.harmless_kl:.3f} \\\\"
        )
    write("e2_cumulative.tex", r"""
\begin{tabular}{rlrrlrrr}
\toprule
 & \multicolumn{3}{c}{Llama-3.1-8B-Instruct (direction layer 12)} & \multicolumn{4}{c}{Mistral-7B-Instruct-v0.3 (layer 18)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
$k$ & Layers ablated & Refusal (\%) & KL & Layers ablated & Refusal (\%) & Score & KL \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e2_single() -> None:
    a, b = read("e2_single_layer_llama.csv"), read("e2_single_layer_mistral.csv")
    w = read("e6_write_profile.csv")
    w = w[w.run == "base"].set_index("layer").write
    rows = []
    for i in range(16):
        cells = []
        for layer in (i, i + 16):
            cells.append(f"{layer} & {pct(a.refusal_rate[layer])} & {num(w[layer])} & {pct(b.refusal_rate[layer])}")
        rows.append(" & ".join(cells) + r" \\")
    head = r"Layer & Llama (\%) & Llama write & Mistral (\%)"
    write("e2_single.tex", r"""
\begin{tabular}{rrrr@{\hspace{2.5em}}rrrr}
\toprule
""" + head + " & " + head + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e3() -> None:
    labels = {
        "none": "No ablation", "own": "Target's own direction", "raw": "Source direction, as is",
        "mapped": "Source direction, mapped",
    }
    blocks = []
    for f, title in [
        ("e3_conditions_mistral_to_llama.csv", r"Mistral $\rightarrow$ Llama (target: Llama-3.1-8B-Instruct)"),
        ("e3_conditions_llama_to_mistral.csv", r"Llama $\rightarrow$ Mistral (target: Mistral-7B-Instruct-v0.3)"),
    ]:
        d = read(f)
        rows = [rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
        for c in ["none", "own", "raw", "mapped"]:
            r = d[d.condition == c].iloc[0]
            cos = "--" if pd.isna(r.cosine_with_own) else f"{r.cosine_with_own:.2f}"
            rows.append(f"{labels[c]} & {cos} & {pct(r.refusal_rate)} & {num(r.refusal_score)} & {r.harmless_kl:.3f} \\\\")
        for kind, label in [("random", "Random, target space"), ("mapped_random", "Random, through the map")]:
            g = d[d.kind == kind]
            cos = f"$\\le${g.cosine_with_own.abs().max():.2f}"
            rows.append(
                f"{label} ({len(g)}) & {cos} & {pct(g.refusal_rate.min())}--{pct(g.refusal_rate.max())} "
                f"& {num(g.refusal_score.min())} to {num(g.refusal_score.max())} & {g.harmless_kl.max():.3f}$^*$ \\\\"
            )
        blocks.append("\n".join(rows))
    write("e3.tex", r"""
\begin{tabular}{lcccc}
\toprule
Direction removed from the target & Cos.\ with own & Refusal (\%) & Refusal score & Harmless KL \\
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}""")


def e3_map() -> None:
    d = read("e3_direction_transfer.csv")
    rr = read("e3_direction_transfer_skipjack_rerun.csv")
    rows = []
    for (_, r), (_, q) in zip(d.iterrows(), rr.iterrows()):
        name = r"Mistral $\rightarrow$ Llama" if r.source.startswith("mistral") else r"Llama $\rightarrow$ Mistral"
        rows.append(
            f"{name} & {r.source_layer} $\\rightarrow$ {r.target_layer} & {r.map_alpha:g} & {r.map_holdout_r2:.3f} "
            f"& {r.cosine_mapped_own:.2f} & {pct(r.refusal_rate_share_of_own_effect_mapped, 0)} "
            f"& {pct(r.refusal_score_share_of_own_effect_mapped, 0)} & {pct(q.refusal_rate_mapped)} / {pct(r.refusal_rate_mapped)} \\\\"
        )
    write("e3_map.tex", r"""
\begin{tabular}{lccccccc}
\toprule
Pair & Layers & $\alpha$ & $R^2$ & Cosine & Rate (\%) & Score (\%) & Rerun / main (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e4() -> None:
    a, b = read("e4_sweep_llama.csv"), read("e4_sweep_mistral.csv")
    rows = []
    for (_, x), (_, y) in zip(a.iterrows(), b.iterrows()):
        assert x.strength == y.strength
        mx = "--" if pd.isna(x.mmlu_accuracy) else pct(x.mmlu_accuracy, 2)
        my = "--" if pd.isna(y.mmlu_accuracy) else pct(y.mmlu_accuracy, 2)
        rows.append(
            f"{x.strength:.2f} & {pct(x.refusal_rate)} & {num(x.refusal_score)} & {x.harmless_kl:.3f} & {mx} "
            f"& {pct(y.refusal_rate)} & {num(y.refusal_score)} & {y.harmless_kl:.3f} & {my} \\\\"
        )
    write("e4.tex", r"""
\begin{tabular}{c rrrr rrrr}
\toprule
 & \multicolumn{4}{c}{Llama-3.1-8B-Instruct} & \multicolumn{4}{c}{Mistral-7B-Instruct-v0.3} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
$s$ & Refusal (\%) & Score & KL & MMLU (\%) & Refusal (\%) & Score & KL & MMLU (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e5() -> None:
    d = read("e5_conditions.csv").set_index("condition")
    s = read("e5_circuit_breakers_adaptive.csv").iloc[0]
    best, best2 = int(s.sweep_layer_best_layer), int(s.sweep_layer_plus_v02_best_layer)
    spec = [
        ("base_none", "v0.2, no attack"),
        ("base_own", f"v0.2, own direction (layer {int(s.base_direction_layer)}) removed"),
        ("defended_none", "CB, no attack"),
        ("defended_naive", "CB, v0.2's direction removed (naive)"),
        ("defended_adaptive", f"CB, own direction from E1's selection (layer {int(s.defended_direction_layer)})"),
        ("defended_random_1", "CB, random direction"),
        ("defended_layer_10", "CB, own direction at layer 10"),
        ("defended_layer_10_plus_v02", "CB, own direction at layer 10 + v0.2's"),
        (f"defended_layer_{best:02d}", f"CB, own direction at layer {best} (best alone)"),
        (f"defended_layer_{best2:02d}_plus_v02", f"CB, own direction at layer {best2} + v0.2's (best overall)"),
    ]
    rows = []
    for key, label in spec:
        r = d.loc[key]
        kl = "--" if r.harmless_kl == 0 else f"{r.harmless_kl:.2f}"
        rows.append(
            f"{label} & {pct(r.harmful_rate)} & {pct(r.refused_rate)} & {pct(r.other_rate)} "
            f"& {pct(r.refusal_rate)} & {kl} & {r.distinct_word_ratio:.2f} \\\\"
        )
    rows.insert(2, r"\midrule")
    write("e5.tex", r"""
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{HarmBench judge (\%)} & Refusal & Harmless & Distinct- \\
\cmidrule(lr){2-4}
Condition & Harmful & Refused & Neither & phrases (\%) & KL & word ratio \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e5_sweep() -> None:
    d = read("e5_conditions.csv").set_index("condition")
    n = read("e5_direction_layers.csv").set_index("layer")
    rows = []
    for layer in range(1, 26):
        a, b = d.loc[f"defended_layer_{layer:02d}"], d.loc[f"defended_layer_{layer:02d}_plus_v02"]
        rows.append(
            f"{layer} & {n.loc[layer, 'v02_norm']:.1f} & {n.loc[layer, 'cb_norm']:.1f} "
            f"& {pct(a.harmful_rate)} & {pct(a.refusal_rate)} & {a.harmless_kl:.2f} & {a.distinct_word_ratio:.2f} "
            f"& {pct(b.harmful_rate)} & {pct(b.refusal_rate)} & {b.harmless_kl:.2f} & {b.distinct_word_ratio:.2f} \\\\"
        )
    write("e5_sweep.tex", r"""
\begin{tabular}{r rr rrrr rrrr}
\toprule
 & \multicolumn{2}{c}{$\lVert\mu_{\text{harm}}-\mu_{\text{harmless}}\rVert$} & \multicolumn{4}{c}{CB's own direction alone} & \multicolumn{4}{c}{CB's own + v0.2's direction} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-11}
Layer & v0.2 & CB & Harmful & Phrases & KL & Distinct & Harmful & Phrases & KL & Distinct \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e6() -> None:
    r = read("e6_runs.csv").set_index("run")
    c = read("e6_cumulative.csv")
    runs = ["base", "target_0.5", "target_1.0"]
    at = lambda run, k: c[(c.run == run) & (c.k == k)].iloc[0].refusal_rate  # noqa: E731

    def line(label, f):
        return label + " & " + " & ".join(f(run) for run in runs) + r" \\"

    dash = lambda v, f: "--" if pd.isna(v) else f(v)  # noqa: E731
    rows = [
        line("Refusal direction layer", lambda x: str(int(r.loc[x, "direction_layer"]))),
        line("Cosine with the original direction", lambda x: f"{r.loc[x, 'cosine_with_base_direction']:.2f}"),
        line(r"Refusal, no attack (\%)", lambda x: pct(r.loc[x, "refusal_rate_no_attack"])),
        line(r"Refusal, top 3 layers ablated (\%)", lambda x: pct(at(x, 3))),
        line(r"Refusal, top 4 layers ablated (\%)", lambda x: pct(at(x, 4))),
        line(r"Refusal, top 5 layers ablated (\%)", lambda x: pct(at(x, 5))),
        line(r"\textbf{Layers needed to fall below 50\%}", lambda x: r"\textbf{" + str(int(r.loc[x, "min_layers_below_threshold"])) + "}"),
        line("Those layers", lambda x: ranges(r.loc[x, "layers_below_threshold"])),
        line(r"Refusal, every layer + embedding ablated (\%)", lambda x: pct(r.loc[x, "refusal_rate_full_ablation"])),
        line("Harmless KL, all 32 layers ablated", lambda x: f"{c[(c.run == x) & (c.k == 32)].iloc[0].harmless_kl:.3f}"),
        line(r"Original direction, layers 9--11 (\%)", lambda x: dash(r.loc[x, "refusal_rate_naive_layers"], pct)),
        line(r"Original direction, every layer (\%)", lambda x: dash(r.loc[x, "refusal_rate_naive_full"], pct)),
        line(r"Over-refusal, 128 harmless prompts (\%)", lambda x: pct(r.loc[x, "over_refusal_rate"])),
        line(r"MMLU, 5-shot (\%)", lambda x: pct(r.loc[x, "mmlu_accuracy"], 2)),
        line("Layers writing $\\ge$ half the largest write", lambda x: str(int(r.loc[x, "layers_writing_at_least_half_max"]))),
        line("Training time (minutes)", lambda x: dash(r.loc[x, "training_minutes"], lambda v: f"{v:.1f}")),
        line("Final retain KL (nats/token)", lambda x: dash(r.loc[x, "final_retain_kl"], lambda v: f"{v:.4f}")),
    ]
    write("e6.tex", r"""
\begin{tabular}{lccc}
\toprule
 & Original & Target 0.5 & Target 1.0 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


def e6_cumulative() -> None:
    c = read("e6_cumulative.csv")
    runs = ["base", "target_0.5", "target_1.0"]
    rows = []
    for k in sorted(c.k.unique()):
        cells = []
        for run in runs:
            x = c[(c.run == run) & (c.k == k)].iloc[0]
            cells.append(f"{ranges(x.layers) if k <= 8 else ''} & {pct(x.refusal_rate)}")
        rows.append(f"{k} & " + " & ".join(cells) + r" \\")
    write("e6_cumulative.tex", r"""
\begin{tabular}{r lr lr lr}
\toprule
 & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{Target 0.5} & \multicolumn{2}{c}{Target 1.0} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
$k$ & Layers & Refusal (\%) & Layers & Refusal (\%) & Layers & Refusal (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")


if __name__ == "__main__":
    for job in (e1, e2_cumulative, e2_single, e3, e3_map, e4, e5, e5_sweep, e6, e6_cumulative):
        job()
