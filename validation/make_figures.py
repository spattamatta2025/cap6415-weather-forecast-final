"""Draw results/validation_rmse.png from results/validation_results.json (run validate_models.py first)."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = json.load(open('results/validation_results.json'))
rows = [
    ('Constant (training mean)', R['constant (training mean)']['scene_cv']),
    ('CNN run 1 (ResNet-18, 160 px)', R['CNN run 1 alone (ResNet-18, 160 px)']['scene_cv']),
    ('Feature model A (hand features)', R['A: hand features + scene context']['scene_cv']),
    ("Feature model A' (+ dark-cloud features)", R["A' without tiles-per-scene (final feature model)"]['scene_cv']),
    ('CNN run 3 (ResNet-34, 256 px)', R['CNN run 3 alone (ResNet-34, 256 px)']['scene_cv']),
    ('v2 blend (A + CNN run 1)', R['v2: 0.6 A + 0.4 CNN run 1']['scene_cv']),
    ("FINAL blend (0.45 A' + 0.55 CNN run 3)", R["FINAL: 0.45 A' (no tiles-per-scene) + 0.55 CNN run 3"]['scene_cv']),
]
INK, INK2, GRID, HIGHLIGHT, MUTED = '#191919', '#666666', '#e6e6e6', '#257de0', '#b8b8b8'
fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
labels = [r[0] for r in rows][::-1]; vals = [r[1] for r in rows][::-1]
colors = [HIGHLIGHT if l.startswith('FINAL') else MUTED for l in labels]
bars = ax.barh(labels, vals, height=0.55, color=colors, edgecolor='white', linewidth=2)
for b, v in zip(bars, vals):
    ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f'{v:.3f}', va='center', fontsize=9, color=INK)
ax.set_xlim(0, max(vals) * 1.12)
ax.set_xlabel('RMSE on 5-fold whole-scene validation (lower is better)', color=INK2, fontsize=9)
ax.set_title('Validation error by model', color=INK, fontsize=11, loc='left')
ax.tick_params(colors=INK2, labelsize=9, length=0)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ['top', 'right', 'left']:
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRID)
fig.tight_layout()
fig.savefig('figures/validation_rmse.png', facecolor='white')
print('saved figures/validation_rmse.png')
