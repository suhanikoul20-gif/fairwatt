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
V, H = R["visits"], L("more.json"); f, ax = plt.subplots(figsize=(3.45, 2.6)); x = [500, 1000, 2000, 4000]
for n, c, m, l in (("gbm_all", "#0b6e69", "o", "Boosted trees"), ("logreg", "#c4581c", "s", "Logistic regression")): ax.plot([0] + x, [0] + [V[n][str(v)] for v in x], color=c, marker=m, ms=5, lw=1.8, label=l)
ax.plot([0, 4000], [0, 4000 * .0889], color="#1b2430", lw=.9, ls=(0, (4, 3)), label="Random visits"); ax.set(xlabel="Homes inspected", ylabel="Theft cases found", xlim=(0, 4150), ylim=(0, 2100)); ax.grid(axis="y", color="#e3e7ee", lw=.6); ax.legend(frameon=False, fontsize=7.6); save(f, "visits.png")
f, ax = plt.subplots(figsize=(3.45, 2.6)); x = [15, 30, 60, 90, 180, 305]
for q, c, m in (("90", "#0b6e69", "o"), ("50", "#9a6200", "s")): ax.plot(x, [H["delay"][str(d)][q] for d in x], color=c, marker=m, ms=5, lw=1.8, label=f"{q}% of use hidden")
ax.axhline(W["trained on tampering"]["untouched"], color="#1b2430", lw=.9, ls=(0, (4, 3)), label="Untouched homes flagged"); ax.set(xlabel="Days since tampering began", ylabel="Tampered homes caught (%)", ylim=(0, 100), xlim=(0, 315)); ax.grid(axis="y", color="#e3e7ee", lw=.6); ax.legend(frameon=False, fontsize=7.6, loc="upper left"); save(f, "delay.png")
f, ax = plt.subplots(figsize=(7.1, 1.75)); ax.set(xlim=(0, 100), ylim=(0, 24)); ax.axis("off")
def box(x, y, w, h, t, s, c): ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", fc=c, ec="none")); ax.text(x + w / 2, y + h * .66, t, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1b2430"); ax.text(x + w / 2, y + h * .3, s, ha="center", va="center", fontsize=6.3, color="#1b2430")
arr = lambda a, b: ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#566173", lw=1.1, shrinkA=0, shrinkB=0))
g, t, o = "#eef1f5", "#d3ebe8", "#f8e1d3"; box(0, 7.5, 16, 9, "Meter record", "1,034 daily readings", g); box(20, 7.5, 16, 9, "95 numbers", "79 use, 16 gaps", g)
box(41, 13.5, 19, 9, "Main detector", "trained on past cases", t); box(63, 13.5, 16.5, 9, "p-value", "against honest homes", t); box(83, 13.5, 17, 9, "Inspection list", "chosen share honest", t)
box(41, 1.5, 19, 9, "Tampering detector", "trained on simulations", o); box(63, 1.5, 16.5, 9, "p-value", "against honest homes", o); box(83, 1.5, 17, 9, "Tampering alert", "p-value of 0.05 or less", o)
for a, b in (((16, 12), (20, 12)), ((36, 13), (41, 18)), ((36, 11), (41, 6)), ((60, 18), (63, 18)), ((79.5, 18), (83, 18)), ((60, 6), (63, 6)), ((79.5, 6), (83, 6))): arr(a, b)
save(f, "system.png")
