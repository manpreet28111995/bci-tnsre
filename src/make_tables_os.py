import json
import os

from config import OS_EPS_GRID

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "tables")
S0 = json.load(open(os.path.join(RES, "summary.json")))
SO = json.load(open(os.path.join(RES, "summary_os.json")))
A = SO["a"]


def pct(v, d=1):
    return "%.*f" % (d, 100 * v)


def cell(ci):
    return "%s [%s, %s]" % (pct(ci[0]), pct(ci[1]), pct(ci[2]))


def pv(p):
    return "$<$0.001" if p < 0.001 else "%.3f" % p


def sg(v):
    return "$%s%.1f$" % ("+" if v >= 0 else "-", abs(v))


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(text)


def main_table():
    acc, mia, stroke = A["accuracy"], A["mia"], A["stroke"]
    T = S0["table"]
    rows = []
    for k, label in (("central", "EEGNet, centralised"), ("fedavg", "EEGNet, FedAvg"), ("dpfedavg", "EEGNet, DP-FedAvg, $\\varepsilon=8.8$")):
        r = T[k]
        rows.append("%s & %s & %s & %.2f & %s \\\\" % (label, cell(acc["eegnet_" + k]["mean_ci"]), "8.8" if k == "dpfedavg" else "$\\infty$", r["mia_patient_auc"]["mean"], pct(r["stroke_ext_mean"]["mean"])))
    rows[0] = rows[0].replace("& -- &", "& $\\infty$ &")
    rows[1] = rows[1].replace("& -- &", "& $\\infty$ &")
    for k, label, e in (("fedbs", "EEGNet, FedBS", "$\\infty$"), ("dpfedbs", "EEGNet, DP-FedBS, $\\varepsilon=8.8$", "8.8")):
        rows.insert(2 if k == "fedbs" else 4, "%s & %s & %s & n/a & n/a \\\\" % (label, cell(acc["eegnet_" + k]["mean_ci"]), e))
    rows.append("\\midrule")
    rows.append("TS+LR (OAS covariance), pooled & %s & $\\infty$ & n/a & n/a \\\\" % cell(acc["eegnet_tslr"]["mean_ci"]))
    rows.append("Logistic, same features, pooled & %s & $\\infty$ & %.2f & n/a \\\\" % (cell(acc["pooled_lr"]["mean_ci"]), mia["pooled_lr"]["patient_auc"]["mean"]))
    rows.append("Logistic, FedAvg, non-private & %s & $\\infty$ & n/a & n/a \\\\" % cell(acc["fedavg_lr"]["mean_ci"]))
    rows.append("One-shot, non-private & %s & $\\infty$ & %.2f & %s \\\\" % (cell(acc["clip_only"]["mean_ci"]), mia["clip_only"]["patient_auc"]["mean"], pct(stroke["clip_only"]["mean_ci"][0])))
    rows.append("\\midrule")
    for e in (1, 8.8):
        k = "%g" % e
        rows.append("Logistic, DP-FedAvg & %s & %g & %.2f & n/a \\\\" % (cell(acc["it_" + k]["mean_ci"]), e, mia["it_" + k]["patient_auc"]["mean"]))
        rows.append("One-shot, DP (proposed) & %s & %g & %.2f & %s \\\\" % (cell(acc["dp_" + k]["mean_ci"]), e, mia["dp_" + k]["patient_auc"]["mean"], pct(stroke["dp_" + k]["mean_ci"][0])))
    write("os_main.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nMethod & Accuracy (\\%) & $\\varepsilon$ & AUC$_{\\mathrm{pat}}$ & Stroke (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def sweep_table():
    acc, mia = A["accuracy"], A["mia"]
    rows = []
    for e in OS_EPS_GRID:
        k = "%g" % e
        rows.append("%g & %.2f & %s & %s & %.2f \\\\" % (e, acc["dp_" + k]["z"], cell(acc["dp_" + k]["mean_ci"]), cell(acc["it_" + k]["mean_ci"]), mia["dp_" + k]["patient_auc"]["mean"]))
    write("os_sweep.tex", "\\begin{tabular}{@{}cccccc@{}}\n\\toprule\n$\\varepsilon$ & $z$ & One-shot (\\%) & Iterative (\\%) & AUC$_{\\mathrm{pat}}$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n".replace("cccccc", "ccccc"))
    t = open(os.path.join(OUT, "os_sweep.tex")).read().replace("{@{}cccccc@{}}", "{@{}ccccc@{}}")
    write("os_sweep.tex", t)


def tests_table():
    names = {("dp_1", "dpfedavg"): "One-shot $\\varepsilon=1$ vs. EEGNet DP-FedAvg $\\varepsilon=8.8$",
             ("dp_8.8", "dpfedavg"): "One-shot vs. EEGNet DP-FedAvg, $\\varepsilon=8.8$",
             ("dp_1", "it_1"): "One-shot vs. iterative logistic, $\\varepsilon=1$",
             ("dp_2", "it_2"): "One-shot vs. iterative logistic, $\\varepsilon=2$",
             ("dp_8.8", "it_8.8"): "One-shot vs. iterative logistic, $\\varepsilon=8.8$",
             ("clip_only", "fedavg"): "One-shot vs. EEGNet FedAvg, non-private",
             ("clip_only", "central"): "One-shot vs. EEGNet centralised, non-private",
             ("clip_only", "tslr"): "One-shot vs. pooled TS+LR, non-private",
             ("dp_8.8", "clip_only"): "One-shot $\\varepsilon=8.8$ vs. non-private",
             ("dp_1", "clip_only"): "One-shot $\\varepsilon=1$ vs. non-private",
             ("dp_8.8", "dpfedbs"): "One-shot vs. EEGNet DP-FedBS, $\\varepsilon=8.8$",
             ("dp_1", "dpfedbs"): "One-shot $\\varepsilon=1$ vs. EEGNet DP-FedBS $\\varepsilon=8.8$",
             ("clip_only", "fedbs"): "One-shot vs. EEGNet FedBS, non-private"}
    rows = []
    for t in A["paired_tests"]:
        rows.append("%s & %s [%s, %s] & %s \\\\" % (names[(t["a"], t["b"])], sg(100 * t["diff"]), sg(100 * t["ci"][0]), sg(100 * t["ci"][1]), pv(t["p_holm"])))
    write("os_tests.tex", "\\begin{tabular}{@{}p{1.85in}cc@{}}\n\\toprule\nComparison & Difference (points) & $p_{\\mathrm{Holm}}$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def attack_table():
    rows = []
    for k, label in (("nonprivate", "Non-private"), ("1", "DP, $\\varepsilon=1$"), ("8.8", "DP, $\\varepsilon=8.8$")):
        a = A["attack"][k]
        rows.append("%s & %s & %s & %s & %s \\\\" % (label, pct(a["acc_clean"]["mean"]), pct(a["acc_attacked"]["mean"]), pct(a["accept_clean"]["mean"]), pct(a["accept_attacked"]["mean"])))
    write("os_attack.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Accuracy (\\%)} & \\multicolumn{2}{c}{Windows accepted (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nDecoder & Clean & Attacked & Clean & Attacked \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def ablation_table():
    d = json.load(open(os.path.join(RES, "ablation_os_summary.json")))
    names = [("clip_1", "Clip $C=1$"), ("clip_2", "Clip $C=2$"), ("clip_4", "Clip $C=4$ (default)"), ("clip_8", "Clip $C=8$"), ("clip_16", "Clip $C=16$"),
             ("no_alignment", "No Euclidean alignment"), ("global_norm", "Pooled instead of client z-scoring")]
    rows = []
    for k, label in names:
        v = d[k]
        rows.append("%s & %s & %s & %s \\\\" % (label, *[("%.1f $\\pm$ %.1f" % (100 * v[m][0], 100 * v[m][1])) for m in ("nonprivate", "1", "8.8")]))
    write("os_ablation.tex", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nVariant & Non-private & $\\varepsilon=1$ & $\\varepsilon=8.8$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def cross_table():
    if "b" not in SO:
        return
    B = SO["b"]
    rows = []
    for tag, label in (("pn_to_dr", "PhysioNet $\\rightarrow$ Dreyer"), ("dr_to_pn", "Dreyer $\\rightarrow$ PhysioNet")):
        e = B[tag]
        rows.append("%s & %d & %s & %s & %s \\\\" % (label, e["n_train"], cell(e["nonprivate"]), cell(e["dp"]["8.8"]), cell(e["dp"]["1"])))
    for train, label in (("pn_only", "PhysioNet only"), ("dr_only", "Dreyer only"), ("pooled", "Both pooled")):
        for ds, dsl in (("pn", "PhysioNet"), ("dr", "Dreyer")):
            e = B["pooled"]["%s_%s" % (train, ds)]
            rows.append("%s, test %s & %d & %s & %s & %s \\\\" % (label, dsl, round(e["n_train"]), cell(e["nonprivate"]), cell(e["dp"]["8.8"]), cell(e["dp"]["1"])))
    write("os_cross.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nTraining and test data & $N$ & Non-private & $\\varepsilon=8.8$ & $\\varepsilon=1$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main_table()
    sweep_table()
    tests_table()
    attack_table()
    ablation_table()
    cross_table()
