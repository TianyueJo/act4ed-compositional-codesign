"""Build static README equations without relying on a browser math renderer."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EQUATIONS = {
    "budget_success": (
        r"$q_\pi(r)=\mathrm{Pr}_\mu[\,\mathrm{success}\;\wedge\;T\leq D"
        r"\;\wedge\;C\leq C_{\max}\,],\qquad r=(D,C_{\max})$",
        "Probability of success within the time and contact budgets",
    ),
    "choose_design": (
        r"$\pi^*(r)\in\mathrm{arg\,max}_{\pi\in\Pi}\;q_\pi(r)$",
        "Choose a candidate design maximizing budget-success probability",
    ),
    "minimal_budgets": (
        r"$\mathcal{A}_p=\mathrm{Min}\{\,r:\max_{\pi\in\Pi}\;q_\pi(r)\geq p\,\}$",
        "Pareto-minimal budgets meeting the required success probability",
    ),
    "kleisli_composition": (
        r"$(L\star K)(u,z\mid x)=\sum_y\;\sum_{a+b=u}"
        r"K(a,y\mid x)\,L(b,z\mid y)$",
        "Kleisli composition sums path probabilities and adds resource costs",
    ),
}


def main():
    output = Path(__file__).resolve().parents[1] / "docs" / "equations"
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": "act4ed-equations-v1"}):
        for name, (formula, title) in EQUATIONS.items():
            fig = plt.figure(figsize=(10, 0.8), facecolor="white")
            fig.text(0.02, 0.5, formula, fontsize=18, va="center", color="#172b45")
            fig.savefig(
                output / f"{name}.svg",
                bbox_inches="tight",
                pad_inches=0.16,
                facecolor="white",
                metadata={"Title": title, "Date": None},
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
