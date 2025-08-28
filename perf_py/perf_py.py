from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import perfplot
from matplotlib import mcolors
from scipy.optimize import curve_fit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    from perfplot._main import PerfplotData


class PerfSpecs:
    def __init__(
        self,
        x_vals: Sequence[int],  # n_range
        args_kernels: Sequence[Any],  # Arguments of kernels. 1to1 mapping with `x_vals`
        kernels: Sequence[Callable],
        xlabel: str,
        labels: Sequence[str],  # Names of kernels
        fname: str,
        fits: Sequence[tuple[str, int]] | None = None,  # ("log", n_min)
        title: str | None = None,  # title plot
    ) -> None:
        self.x_vals = x_vals
        self.args_kernels = args_kernels
        self.kernels = kernels
        self.xlabel = xlabel
        self.labels = labels
        self.fname = fname
        self.fits = fits
        self.title = title
        self.setup = self._setup()

    def _setup(self):
        """Return a setup function that serves precomputed objects sequentially."""
        iterator = iter(self.args_kernels)

        def setup(_):
            # ignore `n` and just return the next object
            return next(iterator)

        return setup


def perf(ps: PerfSpecs, show: bool = False) -> None:
    try:
        with open(ps.fname + ".pkl", "rb") as inp:
            print(f"File {ps.fname}.pkl already exists.")
            perf_out = pickle.load(inp)
    except FileNotFoundError:
        print(f"x values: {ps.x_vals}\n")
        perf_out = perfplot.bench(
            setup=ps.setup,
            kernels=ps.kernels,
            labels=ps.labels,
            n_range=ps.x_vals,
            xlabel=ps.xlabel,
            equality_check=None,  # set to None to disable "correctness" assertion
        )
        with open(ps.fname + ".pkl", "wb") as outp:
            pickle.dump(perf_out, outp, pickle.HIGHEST_PROTOCOL)
            print(f"Benchmark saved at {ps.fname}.pkl")

    _plot(ps, perf_out, show)


def _plot(
    ps: PerfSpecs,
    perf_out: PerfplotData,
    show: bool = False,
) -> None:
    """Plot benchmark data"""
    plt.style.use("default")
    palette = mcolors.TABLEAU_COLORS.values()

    x_vals, y_vals = perf_out.n_range, perf_out.timings_s

    labels = ps.labels  # They all have the same labels
    xlabel = ps.xlabel
    ylabel = "Time (s)"

    fig, ax = plt.subplots()

    for i, (y, label, c) in enumerate(zip(y_vals, labels, palette)):
        ax.plot(x_vals, y, "o", label=label, c=c)

        if ps.fits:
            fit_type, xmin = ps.fits[i]
            if fit_type == "powerlaw":
                if fit_results := _fit_powerlaw(x_vals, y, xmin):
                    popt, x_ref, y_ref = fit_results
                    ax.plot(x_ref, y_ref, "--", c=c, label=f"Fit y = ~x^{popt[1]:.1f}")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xscale("log")
    ax.set_yscale("log")
    if ps.title:
        ax.set_title(ps.title)

    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    fig.savefig(ps.fname + ".png", bbox_inches="tight")
    if show:
        plt.show()


def _fit_powerlaw(xs: Sequence[int], ys: Sequence[float], x_min: int):
    def f(x, a, r):
        return a + r * x

    nodes_msk = np.array(xs) >= x_min
    if sum(nodes_msk) > 2:  # Fit to 3 data points at least.
        idx_min = np.argmax(nodes_msk)
        popt, _ = curve_fit(f, np.log(xs[idx_min:]), np.log(ys[idx_min:]))

        a = np.exp(popt[0])
        r = popt[1]

        x_ref = np.linspace(xs[0], xs[-1], 1000)
        y_ref = a * x_ref**r

        return popt, x_ref, y_ref
