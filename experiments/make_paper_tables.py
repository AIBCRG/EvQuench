"""LaTeX tables for the manuscript, generated from results/raw/*.json."""
import glob, os
from common import *
import numpy as np

P = os.path.join(ROOT, "paper")


def write(name, body):
    body = body.replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    with open(os.path.join(P, name + ".tex"), "w") as f:
        f.write(body)
    print("wrote", name)


# ---- critical dT
dtc = []
for f in glob.glob(os.path.join(RES, "raw", "dtc_*.json")):
    dtc += jload(os.path.basename(f))
rows = []
for m, lab in (("alumina", "Alumina"), ("zirconia", "3Y-TZP"), ("sic", "SiC")):
    for h in sorted(set(r["h"] for r in dtc if r["material"] == m)):
        rr = [r for r in dtc if r["material"] == m and r["h"] == h]
        lat = np.array([r["dTc_lattice"] for r in rr]); beam = np.mean([r["dTc_beam_weakest_link"] for r in rr])
        man = np.mean([r["dTc_manson"] for r in rr]); bi = np.mean([r["Bi"] for r in rr])
        rows.append(f"{lab} & {h:.0e} & {bi:.1f} & {lat.min():.0f}--{lat.max():.0f} & {beam:.0f} & {man:.0f} & {lat.mean()/beam:.2f}\\\\")
        lab = ""
write("table_dtc", r"""\begin{table}[t]
\centering\footnotesize
\caption{Critical quench temperature difference $\Delta T_c$ (K): lattice (two seeds) against beam theory with weakest-link edge strength and Manson's closed form.}
\label{tab:dtc}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Material & $h$ (W\,m$^{-2}$K$^{-1}$) & Bi & Lattice & Beam & Manson & Ratio\\
\midrule
""" + "\n".join(rows).replace("e+03", "e3").replace("e+04", "e4").replace("e+05", "e5") + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- fracture sweep
fr = jload("fracture.json")
rows = []
for T0 in sorted(set(r["T0"] for r in fr["runs"])):
    rr = [r for r in fr["runs"] if r["T0"] == T0]
    nb = np.mean([r["n_broken"] for r in rr]); edge = np.mean([r["n_cracks"][1] for r in rr])
    dep = np.mean([r["max_depth_mm"] for r in rr])
    t1 = [r["first_crack_ms"] for r in rr if r["first_crack_ms"] is not None and r["n_broken"] > 5]
    rows.append(f"{T0-20:.0f} & {nb:.0f} & {edge:.1f} & " + (f"{10.24/edge:.2f}" if edge > 0 else "--") +
                f" & {dep:.2f} & " + (f"{np.mean(t1):.1f}" if t1 else "--") + r"\\")
write("table_sweep", r"""\begin{table}[t]
\centering\footnotesize
\caption{Alumina quench-severity sweep ($h=3\times10^4$\,W\,m$^{-2}$K$^{-1}$, 500\,ms, mean of two seeds). Crack count at 0.2\,mm depth across the 10.24\,mm window.}
\label{tab:sweep}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}cccccc@{}}
\toprule
$\Delta T$ (K) & Broken bonds & Cracks & Spacing (mm) & Max depth (mm) & First crack (ms)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- thermometry
th = jload("thermometry.json")
rows = []
for m, lab in (("T_nom", "Nominal $C$"), ("T_cal", "Flat-field $\\hat C_i$")):
    rr = [r for r in th["per_run"] if r["method"] == m]
    for T0 in (600, 800, 1000):
        q = [r for r in rr if f"_T{T0}_" in r["file"]]
        rows.append(f"{lab} & {T0} & {np.mean([r['rmse'] for r in q]):.1f} & {np.mean([r['bias'] for r in q]):+.1f} & {np.mean([r['p95_abs'] for r in q]):.1f}\\\\")
        lab = ""
write("table_thermo", r"""\begin{table}[t]
\centering\footnotesize
\caption{Event thermometry error ($4\times4$-pixel blocks with $T\ge550$\,\textdegree{}C, five times, three seeds).}
\label{tab:thermo}
\begin{tabular}{@{}lcccc@{}}
\toprule
Thresholds & $T_0$ (\textdegree{}C) & RMSE (K) & Bias (K) & 95th pct.\ (K)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- detection
det = jload("detection.json")
names = dict(passive_nominal="Passive, nominal $C$", passive_cal_est="Passive, flat-field $\\hat C_i$",
             passive_cal_true="Passive, ideal $C_i$", led="850\\,nm LED")
rows = []
for m in ("passive_nominal", "passive_cal_est", "passive_cal_true", "led"):
    lab = names[m] + f" ($z={det['tuning'][m]['z_high']:g}$)"
    for T0 in (600, 800, 1000):
        rr = [r for r in det["test"][m] if r["T0"] == T0]
        Pm = np.mean([r["precision"] for r in rr]); Rm = np.mean([r["recall"] for r in rr]); F = [r["f1"] for r in rr]
        rows.append(f"{lab} & {T0} & {Pm:.2f} & {Rm:.2f} & {np.mean(F):.2f}\\\\")
        lab = ""
    rows.append(r"\addlinespace[2pt]")
rec = []
for m in ("passive_cal_est", "passive_cal_true", "led"):
    rv = det["recall_vs_opening"][m]["recall"]
    rec.append(names[m] + " & " + " & ".join(f"{x:.2f}" for x in rv) + r"\\")
oth = []
for m in ("led", "passive_cal_est"):
    for r in det["other"].get(m, []):
        mat = {"alumina": "Alumina (boiling)", "zirconia": "3Y-TZP", "sic": "SiC (no cracks)"}[r["material"]]
        oth.append(f"{'LED' if m == 'led' else 'Passive, $\\hat C_i$'} & {mat} & {r['n_gt']} & {r['n_det']} & {r['precision']:.2f} & {r['recall']:.2f}\\\\")
write("table_detect", r"""\begin{table}[t]
\centering\footnotesize
\caption{Crack-pixel detection on held-out seeds (1--2), 3\,px tolerance; threshold tuned on seed 0.}
\label{tab:detect}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Mode (threshold) & $T_0$ (\textdegree{}C) & Precision & Recall & F1\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering\footnotesize
\caption{Recall of ground-truth crack pixels by final crack opening (held-out alumina runs).}
\label{tab:recall}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Mode & $<$0.5 & 0.5--1 & 1--2 & 2--5 & $>$5\,\textmu m\\
\midrule
""" + "\n".join(rec) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering\footnotesize
\caption{Other materials, boiling quench, and the crack-free SiC control ($T_0=800$\,\textdegree{}C).}
\label{tab:other}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
Mode & Case & GT px & Detected px & Precision & Recall\\
\midrule
""" + "\n".join(oth) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- timing
t = det["timing"]
rows = []
for k, lab in (("led", "Rupture"), ("led_vs_opening1um", "Opening $\\ge$1\\,\\textmu m")):
    if k in t:
        e = np.array(t[k]["errors_us"]); a = np.abs(e)
        rows.append(f"{lab} & {len(e)} & {np.median(e)/1e3:+.1f} & {np.median(a)/1e3:.1f} & {np.mean(a<1000)*100:.0f} & {np.mean(a<1e4)*100:.0f} & {np.mean(e<-1000)*100:.0f}\\\\")
write("table_timing", r"""\begin{table}[t]
\centering\footnotesize
\caption{LED-mode crack timing on held-out runs (signed cumulative-excess estimator, detected pixels).}
\label{tab:timing}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Reference & Pixels & Median (ms) & $|$err$|$ med.\ (ms) & $<$1\,ms (\%) & $<$10\,ms (\%) & Early (\%)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- frames
try:
    fr = jload("frames.json")
    rows = []
    for mode, lab in (("led", "LED"), ("passive", "Passive")):
        d = fr[mode]
        def row(name, x):
            e = x["abs_median_err_s"]
            return (f"{name} & {x['bytes_per_s']/1e6:.2f} & {x['hit_frac']*100:.0f} & {x['false_alarm_frac']*100:.0f} & "
                    + (f"{e*1e3:.1f}" if e is not None else "--") + r"\\")
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\")
        rows.append(row("Event camera", d["events"]))
        for k in [k for k in d if k.isdigit()]:
            rows.append(row("Frames, " + format(int(k), ",").replace(",", "{,}") + " fps", d[k]))
    write("table_frames", r"""\begin{table}[t]
\centering\footnotesize
\caption{Event camera against a simulated 12-bit high-speed camera on a $256\times160$ ROI ($T_0=800$\,\textdegree{}C, seed 1). Hits: crack pixels detected no earlier than 1\,ms before the crack; false alarms: detections on matched crack-free pixels.}
\label{tab:frames}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Sensor & Data (MB\,s$^{-1}$) & Hits (\%) & False alarms (\%) & $|$err$|$ med.\ (ms)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
except Exception as ex:
    print("frames table skipped", ex)
