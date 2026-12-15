"""Build results tables (Markdown + CSV) from results/raw/*.json."""
import glob, os, csv
from common import *
import numpy as np

TAB = os.path.join(RES, "tables")
md = []


def table(name, header, rows, caption):
    with open(os.path.join(TAB, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md.append(f"### {caption}\n")
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "---|" * len(header))
    for r in rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md.append("")


# --- T1 verification
v = jload("verify.json")
rows = []
for k in ("ny144_h3000", "ny144_h30000"):
    e = v["heat"][k]["max_abs_err_K"]
    rows.append([f"heat, h = {k.split('_h')[1]} W/m²K", "max |T − T_series| over 10–500 ms", f"{max(e.values()):.2f} K (ΔT = 980 K)"])
for k, lab in (("disorder0.0", "regular"), ("disorder0.2", "disordered (±0.2a)")):
    rows.append([f"lattice stress, {lab}", "max |σ − σ_beam| / max σ_beam", f"{v['elastic'][k]['max_rel_err']*100:.1f} %"])
for C in ("0.1", "0.2", "0.3"):
    d = v["event_law"][f"C{C}_lam850"]
    rows.append([f"events vs Planck, C = {C}, 850 nm", "max |N_sim − N_Planck| (T ≥ 600 °C)",
                 f"{d['max_dev_events_T_ge_600C']:.2f} of {max(d['N_predicted']):.0f} events"])
lat = v["latency"]
rel = [abs(d["latency_s"] - d["predicted_s"]) / d["predicted_s"] for d in lat]
rows.append(["pixel latency vs τ(r) model", "max relative deviation (10^2.5–10^7.5 e⁻/s)", f"{max(rel)*100:.0f} %"])
table("T1_verification", ["module", "check", "result"], rows, "Table 1. Module verification")

# --- T2 critical dT
dtc = []
for f in glob.glob(os.path.join(RES, "raw", "dtc_*.json")):
    dtc += jload(os.path.basename(f))
rows = []
for m in ("alumina", "zirconia", "sic"):
    for h in sorted(set(r["h"] for r in dtc if r["material"] == m)):
        rr = [r for r in dtc if r["material"] == m and r["h"] == h]
        lat_ = [r["dTc_lattice"] for r in rr]
        rows.append([m, f"{h:.0e}", f"{np.mean([r['Bi'] for r in rr]):.2f}",
                     f"{np.mean(lat_):.0f} ± {np.std(lat_):.0f}",
                     f"{np.mean([r['dTc_beam_weakest_link'] for r in rr]):.0f}",
                     f"{np.mean([r['dTc_manson'] for r in rr]):.0f}",
                     f"{np.mean(lat_)/np.mean([r['dTc_beam_weakest_link'] for r in rr]):.2f}"])
if rows:
    table("T2_critical_dT", ["material", "h (W/m²K)", "Biot", "ΔT_c lattice (K)", "beam + weakest link (K)",
                             "Manson (K)", "lattice / beam"], rows, "Table 2. Critical quench ΔT for crack initiation")

# --- T3 fracture sweep
fr = jload("fracture.json")
rows = []
for T0 in sorted(set(r["T0"] for r in fr["runs"])):
    rr = [r for r in fr["runs"] if r["T0"] == T0]
    nb = [r["n_broken"] for r in rr]
    edge = [r["n_cracks"][1] for r in rr]
    dep = [r["max_depth_mm"] for r in rr]
    t1 = [r["first_crack_ms"] for r in rr if r["first_crack_ms"] is not None]
    rows.append([f"{T0-20:.0f}", f"{np.mean(nb):.0f}", f"{np.mean(edge):.1f}",
                 f"{10.24/np.mean(edge):.2f}" if np.mean(edge) > 0 else "–",
                 f"{np.mean(dep):.2f}", f"{np.mean(t1):.1f}" if t1 else "–"])
table("T3_fracture_sweep", ["ΔT (K)", "broken bonds", "cracks at 0.2 mm", "edge spacing (mm)", "max depth (mm)",
                            "first crack (ms)"], rows, "Table 3. Alumina quench-severity sweep (h = 3×10⁴ W/m²K, 2 seeds)")

# --- T4 detection
det = jload("detection.json")
rows = []
names = dict(led="850 nm LED", passive_nominal="passive, nominal C", passive_cal_est="passive, flat-field C",
             passive_cal_true="passive, ideal C")
for m in ("passive_nominal", "passive_cal_est", "passive_cal_true", "led"):
    for T0 in (600, 800, 1000):
        rr = [r for r in det["test"][m] if r["T0"] == T0]
        P = [r["precision"] for r in rr]; R = [r["recall"] for r in rr]; F = [r["f1"] for r in rr]
        rows.append([names[m], f"{T0-20} K", f"{np.mean(P):.2f}", f"{np.mean(R):.2f}", f"{np.mean(F):.2f} ± {np.std(F):.2f}",
                     det["tuning"][m]["z_high"]])
table("T4_detection", ["mode", "ΔT", "precision", "recall", "F1 (seeds 1–2)", "z_high (tuned on seed 0)"], rows,
      "Table 4. Crack-pixel detection on held-out seeds (3-px tolerance)")
rows = []
for m in ("led", "passive_cal_est"):
    for r in det["other"].get(m, []):
        rows.append([names[m], r["material"], r["cooling"], r["n_gt"], r["n_det"], f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}"])
table("T5_other_materials", ["mode", "material", "cooling", "GT crack px", "detected px", "precision", "recall", "F1"],
      rows, "Table 5. Other materials, boiling quench, and the crack-free SiC negative control (ΔT = 780 K)")
rows = []
for m in det["recall_vs_opening"]:
    rv = det["recall_vs_opening"][m]
    rows.append([names[m]] + [f"{x:.2f}" for x in rv["recall"]])
table("T6_recall_vs_opening", ["mode", "<0.5 µm", "0.5–1 µm", "1–2 µm", "2–5 µm", ">5 µm"], rows,
      "Table 6. Recall of crack pixels by final crack opening (held-out alumina runs)")
t = det["timing"]
rows = []
for k, lab in (("led", "vs rupture time"), ("led_vs_opening1um", "vs opening ≥ 1 µm")):
    if k in t:
        e = np.abs(np.array(t[k]["errors_us"]))
        rows.append([lab, len(e), f"{np.median(e)/1e3:.1f} ms", f"{np.mean(e<100)*100:.0f} %", f"{np.mean(e<1000)*100:.0f} %",
                     f"{np.mean(e<10000)*100:.0f} %"])
table("T7_timing", ["reference", "crack pixels", "median |error|", "< 100 µs", "< 1 ms", "< 10 ms"], rows,
      "Table 7. LED-mode crack timing (baseline cumulative-excess estimator)")

# --- T8 thermometry
th = jload("thermometry.json")
rows = []
for m, lab in (("T_nom", "nominal C"), ("T_cal", "flat-field C")):
    rr = [r for r in th["per_run"] if r["method"] == m]
    for T0 in (600, 800, 1000):
        q = [r for r in rr if f"_T{T0}_" in r["file"]]
        rows.append([lab, f"{T0} °C", f"{np.mean([r['rmse'] for r in q]):.1f}", f"{np.mean([r['bias'] for r in q]):+.1f}",
                     f"{np.mean([r['p95_abs'] for r in q]):.1f}"])
table("T8_thermometry", ["thresholds", "T0", "RMSE (K)", "bias (K)", "95th pct |err| (K)"], rows,
      "Table 8. Event thermometry, 4×4 px blocks, pixels at T ≥ 550 °C, 5 times, 3 seeds")

# --- T9 frames
try:
    fr = jload("frames.json")
    rows = []
    for mode in ("led", "passive"):
        d = fr[mode]
        e = d["events"]
        rows.append([mode, "event camera", f"{e['bytes_per_s']/1e6:.2f}", f"{e['hit_frac']*100:.0f} % (FA {e['false_alarm_frac']*100:.1f} %)",
                     f"{e['abs_median_err_s']*1e3:.1f}" if e["abs_median_err_s"] is not None else "–"])
        for k in [k for k in d if k.isdigit()]:
            x = d[k]
            rows.append([mode, f"frames {int(k):,} fps", f"{x['bytes_per_s']/1e6:.2f}", f"{x['hit_frac']*100:.0f} % (FA {x['false_alarm_frac']*100:.1f} %)",
                         f"{x['abs_median_err_s']*1e3:.1f}" if x["abs_median_err_s"] is not None else "–"])
    table("T9_event_vs_frame", ["mode", "sensor", "data rate (MB/s, ROI)", "hits at FA <= 5 %", "median |timing error| (ms)"],
          rows, "Table 9. Event camera vs simulated 12-bit high-speed camera on a 256×160 px ROI (oracle localisation)")
except FileNotFoundError:
    pass

# --- T10 robustness
rb = []
for f in glob.glob(os.path.join(RES, "raw", "robust_*.json")):
    rb += jload(os.path.basename(f))
rows = [[r["mode"], r["variant"], r["n_events"], f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}"]
        for r in sorted(rb, key=lambda r: (r["mode"], r["variant"] != "baseline", r["variant"]))]
if rows:
    table("T10_robustness", ["mode", "variant", "events", "precision", "recall", "F1"], rows,
          "Table 10. Sensitivity study (alumina, ΔT = 780 K, seed 1; frozen detector)")

with open(os.path.join(TAB, "all_tables.md"), "w") as f:
    f.write("\n".join(md))
print("\n".join(md))
