#!/usr/bin/env python3
"""Combines the per-folder summary_zero_shot.csv files written by tools/plot_results.py into the tables of
plan GAP-33 §5.3 (final checkpoint, mean and standard deviation over seeds 1, 2, 3) and checks the drift
windows of §5.4 from metrics.csv. Writes combined_zero_shot.csv and drift_windows.csv next to this file.
Stdlib only. Run from anywhere: python experiments/nova_2026-11-28_gap33/results/compile_tables.py"""
import csv, glob, json, os, statistics as st, collections
OUT = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(OUT)
FOLDERS = [("ATT-QMIX (proposed)", "ATT-QMIX", "run_data/ATT-QMIX"), ("ATT-VDN", "ATT-VDN", "run_data/ATT-VDN"),
           ("VDN-k8", "VDN", "run_data/VDN"), ("IQL-k8", "IQL", "run_data/IQL"), ("QMIX-k8", "QMIX", "run_data/QMIX"),
           ("GCN+GAT mixer (Nov27 arm B)", "ref_Nov27_GNNQMIX-B", "reference_nov27_gcn/GNNQMIX-B"),
           ("GCN+VDN (Nov27)", "ref_Nov27_ABL-VDN-GCN", "reference_nov27_gcn/ABL-VDN-GCN")]
METRICS = ["ep_return_per_agent", "conflict_free", "los_rate", "los_events_per_agent", "min_sep_nm", "mean_abs_drift_deg", "ep_length"]
rows = []
def per_seed(folder, fname="eval_zero_shot.csv"):
    """(train_n, airspace, eval_n) -> {seed: {metric: mean over the 100 episodes}}"""
    out = collections.defaultdict(dict)
    for d in sorted(glob.glob(f"{EXP}/{folder}/*_nova")):
        g = collections.defaultdict(list)
        for x in csv.DictReader(open(f"{d}/{fname}")):
            if x["status"] == "ok": g[(x["train_n"], x["airspace"], int(x["eval_n"]), x["seed"])].append(x)
        for (tn, a, n, s), v in g.items():
            assert len(v) == 100, (d, tn, a, n, len(v))
            out[(tn, a, n)][s] = {m: st.mean(float(y[m]) for y in v) for m in METRICS}
    return out
table = {}
for label, _, folder in FOLDERS:
    ps = per_seed(folder)
    for (tn, a, n), seeds in ps.items():
        if label.startswith("QMIX"):
            # D-035: each QMIX model at its own training size; the n = 9 model at the unseen sizes
            main = (int(tn) == n) or (tn == "9" and n in (10, 20, 50))
            lab = label if main else f"{label} [model n={tn}, appendix]"
        else: lab = label
        assert sorted(seeds) == ["1", "2", "3"], (label, tn, a, n, sorted(seeds))
        for m in METRICS:
            vals = [seeds[s][m] for s in ("1", "2", "3")]
            table[(lab, a, n, m)] = (st.mean(vals), st.stdev(vals))
            rows.append([lab, folder, tn, a, n, m, f"{st.mean(vals):.6g}", f"{st.stdev(vals):.6g}", 3, *[f"{v:.6g}" for v in vals]])
with open(f"{OUT}/combined_zero_shot.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "folder", "train_n", "airspace", "eval_n", "metric", "mean", "std", "seeds", "seed1", "seed2", "seed3"]); w.writerows(rows)
MAIN = [l for l, _, _ in FOLDERS]
def cell(lab, a, n, m, fmt):
    v = table.get((lab, a, n, m)); return "—" if v is None else f"{v[0]:{fmt}} ± {v[1]:{fmt}}"
for a in ("fixed", "density"):
    for m, fmt in (("ep_return_per_agent", ".2f"), ("conflict_free", ".2f"), ("los_rate", ".4f")):
        print(f"\n### {m}, airspace = {a} (final checkpoint, mean ± sd over 3 seeds)")
        print("| eval n | " + " | ".join(MAIN) + " |"); print("|---|" + "---|" * len(MAIN))
        for n in (3, 6, 9, 10, 20, 50):
            print(f"| {n} | " + " | ".join(cell(l, a, n, m, fmt) for l in MAIN) + " |")
print("\n### mean_abs_drift_deg and ep_length, fixed airspace")
for n in (3, 9, 20, 50):
    print(f"n={n}: " + "; ".join(f"{l.split(' ')[0]} drift {cell(l,'fixed',n,'mean_abs_drift_deg','.1f')} len {cell(l,'fixed',n,'ep_length','.0f')}" for l in MAIN[:5]))
print("\n### QMIX appendix: each model at every size, fixed airspace, return | conflict_free | los_rate")
for tn in ("3", "6", "9"):
    for n in (3, 6, 9, 10, 20, 50):
        lab = "QMIX-k8" if (int(tn) == n or (tn == "9" and n in (10, 20, 50))) else f"QMIX-k8 [model n={tn}, appendix]"
        print(f"model n={tn} eval n={n}: {cell(lab,'fixed',n,'ep_return_per_agent','.2f')} | {cell(lab,'fixed',n,'conflict_free','.2f')} | {cell(lab,'fixed',n,'los_rate','.4f')}")
# QMIX rule-chosen checkpoint (Q-17)
pb = per_seed("run_data/QMIX", "eval_zero_shot_best.csv"); pf = per_seed("run_data/QMIX")
print("\n### QMIX final vs rule-chosen checkpoint at its own size, fixed airspace (return | conflict_free)")
for tn in ("3", "6", "9"):
    k = (tn, "fixed", int(tn)); f = [pf[k][s] for s in "123"]; b = [pb[k][s] for s in "123"]
    print(f"n={tn}: final {st.mean(x['ep_return_per_agent'] for x in f):.2f} | {st.mean(x['conflict_free'] for x in f):.2f}   rule-chosen {st.mean(x['ep_return_per_agent'] for x in b):.2f} | {st.mean(x['conflict_free'] for x in b):.2f}")
# drift windows
W = 250000; dr = []
print("\n### Drift check (H7): per run, mean loss per 250k window (min, last), n=largest training size return (best window, last window), mixer gain last, q_tot last")
for label, _, folder in FOLDERS[:5]:
    for d in sorted(glob.glob(f"{EXP}/{folder}/*_nova")):
        a = json.load(open(d + "/config.json"))["args"]; sizes = a["train_n"]; big = max(sizes)
        tr = collections.defaultdict(dict); ev = collections.defaultdict(dict)
        for x in csv.DictReader(open(d + "/metrics.csv")):
            s = int(x["step"])
            if x["split"] == "train" and x["n_agents"] == "0": tr[x["metric"]][s] = float(x["value"])
            if x["split"] == "eval" and x["metric"] == "ep_return_per_agent": ev[int(x["n_agents"])][s] = float(x["value"])
        win = lambda c, i: st.mean([c[s] for s in c if i * W < s <= (i + 1) * W])
        wl = [win(tr["loss"], i) for i in range(8)]; r = [win(ev[big], i) for i in range(8)]
        rt = [st.mean(win(ev[n], i) for n in sizes) for i in range(8)]
        gain = win(tr["mixer_gain_mean"], 7) if "mixer_gain_mean" in tr else float("nan")
        ok_l, ok_r = wl[-1] <= 3 * min(wl), max(r) - r[-1] <= 1.0
        dr.append([label, a["seed"], "-".join(map(str, sizes)), f"{min(wl):.4g}", f"{wl[-1]:.4g}", f"{wl[-1]/min(wl):.2f}", f"{max(r):.2f}", f"{r[-1]:.2f}", f"{rt[-1]:.2f}", f"{gain:.2f}", f"{win(tr['q_tot_mean'],7):.2f}", ok_l, ok_r, max(tr["loss"])])
        print(f"{label:20s} s{a['seed']} n{'-'.join(map(str,sizes)):6s} loss min {min(wl):.4g} last {wl[-1]:.4g} (x{wl[-1]/min(wl):.1f}) | n{big} return best {max(r):.2f} last {r[-1]:.2f} | train-size return last {rt[-1]:.2f} | gain {gain:.2f} | q_tot {win(tr['q_tot_mean'],7):.2f} | loss {'ok' if ok_l else 'DRIFT'} return {'ok' if ok_r else 'DROP'} | final step {max(tr['loss'])}")
with open(f"{OUT}/drift_windows.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "seed", "train_n", "loss_min_window", "loss_last_window", "loss_ratio", "largest_n_return_best_window", "largest_n_return_last_window", "train_size_return_last_window", "mixer_gain_last_window", "q_tot_last_window", "h7_loss_ok", "h7_return_ok", "last_step"]); w.writerows(dr)
