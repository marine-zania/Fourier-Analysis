from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Plot settings
plt.rcParams["figure.figsize"] = [8, 8]
plt.rcParams.update({"font.size": 18})

# Numerical settings
dx = 0.001
L = np.pi
n_terms = 20
kmax = 100

# Build grid and target signal
x = L * np.arange(-1 + dx, 1 + dx, dx)
n = len(x)
nquart = int(np.floor(n / 4))

f = np.zeros_like(x)
f[nquart : 2 * nquart] = (4 / n) * np.arange(1, nquart + 1)
f[2 * nquart : 3 * nquart] = np.ones(nquart) - (4 / n) * np.arange(0, nquart)

# Compute Fourier coefficients up to kmax
A0 = np.sum(f) * dx
A = np.zeros(kmax)
B = np.zeros(kmax)

for k in range(1, kmax + 1):
    A[k - 1] = np.sum(f * np.cos(np.pi * k * x / L)) * dx
    B[k - 1] = np.sum(f * np.sin(np.pi * k * x / L)) * dx

# Plot original signal and incremental partial sums
fig, ax = plt.subplots()
ax.plot(x, f, "-", color="k", linewidth=2, label="Original f(x)")
ax.set_prop_cycle(color=plt.get_cmap("tab10").colors)

fFS = (A0 / 2) * np.ones_like(x)
for k in range(1, n_terms + 1):
    fFS += A[k - 1] * np.cos(np.pi * k * x / L) + B[k - 1] * np.sin(np.pi * k * x / L)
    ax.plot(x, fFS, "-", alpha=0.9)

ax.set_title("Fourier Series Partial Sums")
ax.set_xlabel("x")
ax.set_ylabel("f(x)")

# Save first figure
plot_dir = Path(__file__).resolve().parent.parent / "plots"
plot_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_dir / "fourier_series.png", dpi=300, bbox_inches="tight")

# Compute relative error curve while adding harmonics
ERR = np.zeros(kmax)
fFS = (A0 / 2) * np.ones_like(f)
ERR[0] = np.linalg.norm(f - fFS) / np.linalg.norm(f)

for k in range(1, kmax + 1):
    fFS += A[k - 1] * np.cos(np.pi * k * x / L) + B[k - 1] * np.sin(np.pi * k * x / L)
    ERR[k - 1] = np.linalg.norm(f - fFS) / np.linalg.norm(f)

# Highlight index using the original threshold heuristic
threshold = np.median(ERR) * np.sqrt(kmax) * (4 / np.sqrt(3))
above = np.where(ERR > threshold)[0]
if len(above) == 0:
    r = int(np.argmax(ERR))
else:
    r = int(np.max(above))

# Plot coefficients and relative error
fig2, axs = plt.subplots(2, 1)
k = np.arange(kmax)

A_plot = np.copy(A)
A_plot[0] = A0 / 2

axs[0].semilogy(k, A_plot, color="k", linewidth=2)
axs[0].semilogy(r, A_plot[r], "o", color="b", markersize=10)
axs[0].set_title("Fourier Coefficients")
axs[0].set_xlabel("k")
axs[0].set_ylabel("A_k")

axs[1].semilogy(k, ERR, color="k", linewidth=2)
axs[1].semilogy(r, ERR[r], "o", color="b", markersize=10)
axs[1].set_title("Relative Error")
axs[1].set_xlabel("k")
axs[1].set_ylabel("||f - f_FS|| / ||f||")

fig2.tight_layout()
fig2.savefig(plot_dir / "fourier_series_coefficients.png", dpi=300, bbox_inches="tight")

plt.show()
