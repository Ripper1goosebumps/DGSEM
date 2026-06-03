import os
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path("docs/results/2d/mesh/structured_quad/mesh2d_structured_quad.png")
NX = 10
NY = 10


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 8.0), dpi=180)

    xs = np.linspace(0.0, 1.0, NX + 1)
    ys = np.linspace(0.0, 1.0, NY + 1)

    for x in xs:
        ax.plot([x, x], [0.0, 1.0], color="black", linewidth=0.8)
    for y in ys:
        ax.plot([0.0, 1.0], [y, y], color="black", linewidth=0.8)

    ax.plot([0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0],
            color="black", linewidth=1.2)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xticks(np.arange(0.0, 1.01, 0.1), minor=True)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1), minor=True)

    ax.tick_params(which="major", direction="in", length=5, width=0.8, labelsize=9)
    ax.tick_params(which="minor", direction="in", length=3, width=0.5)

    ax.set_xlabel("X", fontsize=12, fontweight="bold")
    ax.set_ylabel("Y", fontsize=12, fontweight="bold")

    fig.subplots_adjust(left=0.18, right=0.96, top=0.92, bottom=0.18)
    fig.text(0.5, 0.08, "(c) Structured quadrilateral mesh",
             ha="center", va="center", fontsize=13, family="serif")

    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
