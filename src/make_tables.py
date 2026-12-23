import json
import os

from config import *


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "tables")
S = json.load(open(os.path.join(RES, "summary.json")))


def pct(v, d=1):
    return "%.*f" % (d, 100 * v)


def ms(d, scale=1.0, dec=3):
    return "%.*f $\\pm$ %.*f" % (dec, d["mean"] * scale, dec, d["sd"] * scale)


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(text)


def detector_table():
    d = S["detector"]
    rows = []
    for key, label in [("am", "AM injection"), ("surrogate", "Phase randomisation"), ("replay", "Replay (held out)")]:
        rows.append("%s & %.3f & %.3f & %.3f & %.3f \\\\" % (label, d[key + "_cov_auc"]["mean"], d[key + "_cov_tpr"]["mean"], d[key + "_lr_auc"]["mean"], d[key + "_lr_tpr"]["mean"]))
    rows.append("Clean false alarms & \\multicolumn{2}{c}{%.3f} & \\multicolumn{2}{c}{%.3f} \\\\" % (d["fpr_cov"]["mean"], d["fpr_lr"]["mean"]))
    write("detector.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Covariance} & \\multicolumn{2}{c}{Learned spectral} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nAttack & AUC & TPR & AUC & TPR \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    detector_table()
