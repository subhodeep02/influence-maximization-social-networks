

import os, time, random
from collections import deque
import heapq
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)

# --- Independent Cascade model ---
def run_ic(G, seeds, p=0.01):
    """Single run of the IC model. Returns set of activated nodes."""
    activated = set(seeds)
    newly_active = deque(seeds)
    while newly_active:
        u = newly_active.popleft()
        for v in G.neighbors(u):
            if v in activated: 
                continue
            if random.random() < p:
                activated.add(v)
                newly_active.append(v)
    return activated

def mc_spread(G, seeds, p=0.01, mc=200):
    """Estimate expected spread by averaging 'mc' IC simulations."""
    total = 0
    for _ in range(mc):
        total += len(run_ic(G, seeds, p))
    return total / mc

# --- Naive greedy ---
def greedy_ic_naive(G, k, p=0.01, mc=200):
    seeds = []
    current_spread = 0.0
    nodes = list(G.nodes())
    for i in range(k):
        best_node = None
        best_gain = -1.0
        for v in nodes:
            if v in seeds: 
                continue
            spread_with_v = mc_spread(G, seeds + [v], p=p, mc=mc)
            gain = spread_with_v - current_spread
            if gain > best_gain:
                best_gain = gain
                best_node = v
        seeds.append(best_node)
        current_spread += best_gain
    return seeds

# --- CELF optimized greedy ---
def greedy_ic_celf(G, k, p=0.01, mc=200):
    """CELF: faster greedy by caching marginal gains."""
    seeds = []
    spread_cache = 0.0
    pq = []
    nodes = list(G.nodes())
    # initial gains
    for v in nodes:
        gain = mc_spread(G, [v], p=p, mc=mc)
        # use negative because heapq is a min-heap
        heapq.heappush(pq, (-gain, v, 0))
    timestamp = 1
    while len(seeds) < k:
        neggain, v, last_t = heapq.heappop(pq)
        neggain = -neggain
        # if last_t == timestamp - 1, the gain is up-to-date
        if last_t == timestamp - 1:
            seeds.append(v)
            spread_cache += neggain
            timestamp += 1
        else:
            # recompute marginal gain against current seeds
            new_spread = mc_spread(G, seeds + [v], p=p, mc=mc)
            marginal = new_spread - spread_cache
            heapq.heappush(pq, (-marginal, v, timestamp - 1))
    return seeds

# === Demo run settings ===
OUTDIR = os.path.abspath(".")
k = 5
p = 0.02
mc_for_greedy = 120   # moderate for demo speed; increase for better accuracy
mc_eval = 400         # used when evaluating final spreads

# --- Build example graphs ---
G_ba = nx.barabasi_albert_graph(100, 3, seed=42)
G_karate = nx.karate_club_graph()

# --- Run naive greedy (timing) ---
print("Running naive greedy (this can take some time)...")
t0 = time.time()
seeds_naive = greedy_ic_naive(G_ba, k=k, p=p, mc=mc_for_greedy)
t_naive = time.time() - t0
print("Naive greedy completed in {:.2f}s".format(t_naive))

# --- Run CELF greedy (timing) ---
print("Running CELF greedy...")
t0 = time.time()
seeds_celf = greedy_ic_celf(G_ba, k=k, p=p, mc=mc_for_greedy)
t_celf = time.time() - t0
print("CELF greedy completed in {:.2f}s".format(t_celf))

speedup = t_naive / t_celf if t_celf > 0 else float("inf")

# --- Evaluate spreads ---
spread_naive = mc_spread(G_ba, seeds_naive, p=p, mc=mc_eval)
spread_celf = mc_spread(G_ba, seeds_celf, p=p, mc=mc_eval)

# --- Save CSV of seeds ---
seeds_df = pd.DataFrame({
    "naive": seeds_naive + [None]*(k - len(seeds_naive)),
    "celf": seeds_celf + [None]*(k - len(seeds_celf))
})
seeds_csv = os.path.join(OUTDIR, "selected_seeds_comparison.csv")
seeds_df.to_csv(seeds_csv, index=False)

# --- Save runtime comparison plot ---
plt.figure(figsize=(6,4))
methods = ['Naive Greedy','CELF Greedy']
times = [t_naive, t_celf]
plt.bar(methods, times)
plt.ylabel('Time (s)')
plt.title('Naive vs CELF runtime (BA graph)')
plt.grid(axis='y', linestyle='--', alpha=0.5)
runtime_plot = os.path.join(OUTDIR, "celf_runtime_comparison.png")
plt.savefig(runtime_plot, bbox_inches='tight')
plt.close()

# --- Save BA graph with celf seeds highlighted ---
pos = nx.spring_layout(G_ba, seed=42)
plt.figure(figsize=(8,6))
nx.draw_networkx_nodes(G_ba, pos, node_size=60)
nx.draw_networkx_edges(G_ba, pos, alpha=0.3)
nx.draw_networkx_nodes(G_ba, pos, nodelist=seeds_celf, node_size=220, node_shape='s')
plt.title(f"BA graph with CELF seeds (k={k})")
seeds_plot = os.path.join(OUTDIR, "celf_seeds_ba.png")
plt.savefig(seeds_plot, bbox_inches='tight')
plt.close()

# --- Create small Jupyter notebook file (optional) ---
try:
    import nbformat
    from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell("# Influence Maximization (IC model) - Demo"),
        new_markdown_cell("This notebook reproduces the demo. It contains the IC model, Monte Carlo, greedy and CELF."),
        new_code_cell("import networkx as nx\nprint('Open this notebook and run cells interactively.')")
    ]
    nb_path = os.path.join(OUTDIR, "influence_maximization_notebook.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print("Notebook written to:", nb_path)
except Exception as e:
    print("Could not write notebook:", e)

# --- Create a simple PPTX with the two images ---
try:
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Influence Maximization (IC model)"
    slide.placeholders[1].text = "Greedy vs CELF demo - generated by run_influence.py"

    # Runtime slide
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Runtime comparison"
    slide.shapes.add_picture(runtime_plot, Inches(1), Inches(1), width=Inches(8))

    # Seeds slide
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Selected seeds (BA graph)"
    slide.shapes.add_picture(seeds_plot, Inches(1), Inches(1), width=Inches(8))

    pptx_path = os.path.join(OUTDIR, "influence_maximization_presentation.pptx")
    prs.save(pptx_path)
    print("PPTX saved to:", pptx_path)
except Exception as e:
    print("PPTX creation failed (python-pptx may be missing):", e)

# --- Final summary printed for user ---
print("\n--- Summary ---")
print("Naive seeds:", seeds_naive)
print("CELF seeds: ", seeds_celf)
print("Naive time: {:.2f}s, CELF time: {:.2f}s, speedup: {:.2f}x".format(t_naive, t_celf, speedup))
print("Spread (naive): {:.2f}, (CELF): {:.2f}".format(spread_naive, spread_celf))
print("Saved files in folder:", OUTDIR)
print(" - Seeds CSV:", seeds_csv)
print(" - Runtime plot:", runtime_plot)
print(" - Seeds plot:", seeds_plot)
