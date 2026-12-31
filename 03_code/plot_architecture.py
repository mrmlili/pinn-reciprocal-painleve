import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis('off')

# Box definitions: (x, y, width, height, text, color)
boxes = [
    (0.5, 1.5, 1.2, 1.0, "Input\nt", "#e0e0e0"),
    (2.5, 1.0, 1.8, 2.0, "MLP\n(3x64, tanh)", "#a6cee3"),
    (5.0, 2.5, 1.5, 1.0, "Direct\ny_\phi(t)", "#fb9a99"),
    (5.0, 0.5, 1.5, 1.0, "Reciprocal\nw_\phi(t)", "#b2df8a"),
    (7.5, 2.5, 1.5, 1.0, "Residual R_y", "#fdbf6f"),
    (7.5, 0.5, 1.5, 1.0, "Residual R_w", "#fdbf6f"),
    (7.5, 1.5, 1.5, 1.0, "Loss\nL = ||R||^2 + \lambda L_ic", "#ffffff")
]

# Draw boxes
for (x, y, w, h, text, color) in boxes:
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", 
                                  edgecolor="black", facecolor=color, alpha=0.8)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=10, fontweight='bold')

# Draw arrows
arrows = [
    (1.7, 2.0, 2.5, 2.0), # Input to MLP
    (4.3, 2.5, 5.0, 3.0), # MLP to Direct
    (4.3, 1.5, 5.0, 1.0), # MLP to Reciprocal
    (6.5, 3.0, 7.5, 3.0), # Direct to R_y
    (6.5, 1.0, 7.5, 1.0), # Reciprocal to R_w
]

for (x1, y1, x2, y2) in arrows:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), 
                arrowprops=dict(arrowstyle="->", lw=2, color="black"))

# Arrow from transformation to y (w -> 1/w -> y)
ax.annotate("", xy=(6.5, 1.5), xytext=(6.5, 0.5), 
            arrowprops=dict(arrowstyle="->", lw=2, color="black", linestyle="--"))
ax.text(6.6, 1.0, "y = 1/w", fontsize=9, color="red", rotation=90, va='center')

# Arrows to Loss
ax.annotate("", xy=(7.5, 1.8), xytext=(6.5, 3.0), 
            arrowprops=dict(arrowstyle="->", lw=2, color="gray", linestyle=":"))
ax.annotate("", xy=(7.5, 1.2), xytext=(6.5, 1.5), 
            arrowprops=dict(arrowstyle="->", lw=2, color="gray", linestyle=":"))

ax.set_title("PINN Architecture and Reparameterization Pathways", fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig("fig_architecture.pdf", bbox_inches="tight")
plt.close()
print("Architecture schematic generated: fig_architecture.pdf")