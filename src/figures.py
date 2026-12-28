"""Charts for the report and README, drawn from the results files."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
L = lambda n: json.load(open(os.path.join(data.ROOT, "results", n))); R, W = L("results.json"), L("tamper.json"); OUT = os.path.join(data.ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a93a3", "axes.axisbelow": True})
def save(f, n): f.savefig(os.path.join(OUT, n), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(f)
f, ax = plt.subplots(figsize=(3.45, 2.6)); q = [5, 10, 20, 30, 40, 50]; ax.plot([0, 52], [0, 52], color="#1b2430", lw=.9, ls=(0, (4, 3)), label="Limit met exactly")
for n, c, m, l in (("gbm_all", "#0b6e69", "o", "All readings"), ("gbm_blind", "#c4581c", "s", "Gaps hidden")):
    d = R["resplit"][n]; ax.plot(q, [d[str(v / 100)]["wrong"] for v in q], color=c, marker=m, ms=5, lw=1.8, label=l)
ax.set(xlabel="Honest homes allowed on the list (%)", ylabel="Honest homes on the list (%)", xlim=(0, 53), ylim=(0, 53)); ax.grid(axis="y", color="#e3e7ee", lw=.6); ax.legend(frameon=False, fontsize=7.6); save(f, "limit.png")
f, ax = plt.subplots(figsize=(3.45, 2.7)); x = [30, 50, 70, 90]; K = list(W["trained on tampering"]["caught"])
for n, c, m, l in (("trained on tampering", "#0b6e69", "o", "Trained on tampering"), ("trained on past cases", "#c4581c", "s", "Trained on past cases")): ax.plot(x, [sum(W[n]["caught"][k][str(v)] for k in K) / 4 for v in x], color=c, marker=m, ms=5, lw=1.8, label=l)
ax.axhline(5, color="#1b2430", lw=.9, ls=(0, (4, 3)), label="Honest homes flagged (5%)"); ax.set(xlabel="Share of electricity hidden (%)", ylabel="Tampered homes caught (%)", ylim=(0, 100), xticks=x); ax.grid(axis="y", color="#e3e7ee", lw=.6); ax.legend(frameon=False, fontsize=7.6, loc="center left", bbox_to_anchor=(0, .32)); save(f, "tamper.png")
f, ax = plt.subplots(figsize=(3.45, 2.5)); T = [("logreg", "Logistic regression"), ("cnn", "Wide & deep CNN"), ("forest", "Random forest"), ("blend", "Trees + CNN"), ("gbm_all", "Boosted trees"), ("gbm_blind", "Boosted trees, gaps hidden"), ("gbm_gaps", "Boosted trees, ONLY gaps")][::-1]
v = [R["models"][k]["auc"][0] for k, _ in T]; ax.barh([l for _, l in T], v, color=["#c4581c"] * 2 + ["#0b6e69"] * 5, height=.62); [ax.text(a + .004, i, f"{a:.3f}", va="center", fontsize=8) for i, a in enumerate(v)]; ax.set(xlim=(.5, .95), xlabel="AUC (0.5 = guessing)"); ax.tick_params(axis="y", length=0); save(f, "models.png")
