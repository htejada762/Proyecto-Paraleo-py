import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as mpatches

# Cargar snapshots guardados (73 frames: cada 5 días de 0 a 365)
seq = np.load("resultados/snapshots_secuencial.npy")
par = np.load("resultados/snapshots_paralelo.npy")

n_frames = min(len(seq), len(par))
cada_n_dias = 5

# Paleta de colores: 0=Susceptible (azul claro), 1=Infectado (rojo), 2=Removido (gris oscuro)
cmap = ListedColormap(["#E3F2FD", "#E53935", "#546E7A"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
fig.patch.set_facecolor("white")

im1 = ax1.imshow(seq[0], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
im2 = ax2.imshow(par[0], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

ax1.set_title("Secuencial (1 core)", fontsize=12, fontweight="bold")
ax2.set_title("Paralelo (4 cores + Ghost-cells)", fontsize=12, fontweight="bold")
for ax in (ax1, ax2):
    ax.set_xticks([])
    ax.set_yticks([])

titulo = fig.suptitle("Simulación SIR 2-D (1000×1000) — Día 0", fontsize=14, fontweight="bold")

# Leyenda inferior
leyenda = [
    mpatches.Patch(color="#E3F2FD", label="Susceptible (S)"),
    mpatches.Patch(color="#E53935", label="Infectado (I)"),
    mpatches.Patch(color="#546E7A", label="Removido (R)"),
]
fig.legend(handles=leyenda, loc="lower center", ncol=3, frameon=False, fontsize=11)
plt.tight_layout(rect=[0, 0.06, 1, 0.93])

def actualizar(frame):
    im1.set_data(seq[frame])
    im2.set_data(par[frame])
    titulo.set_text(f"Simulación SIR 2-D (1000×1000) — Día {frame * cada_n_dias}")
    return [im1, im2, titulo]

print("Generando animación side-by-side (resultados/comparacion_sir.gif)...")
anim = FuncAnimation(fig, actualizar, frames=n_frames, interval=120, blit=False)
anim.save("resultados/comparacion_sir.gif", writer=PillowWriter(fps=8))
plt.close()
print("¡Listo! Animación guardada en: resultados/comparacion_sir.gif")