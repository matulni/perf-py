"""Module for performing scaling analysis with the library `perfplot`. Benchmark data and plots are automatically generated and stored."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import perfplot
from scipy.optimize import curve_fit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    import numpy.typing as npt
    from perfplot._main import PerfplotData


class PerfSpecs:
    """A class for managing the benchmark run specifications.

    Attributes
    ----------
        x_vals : Sequence[int]
            Free parameter in the scaling analysis.
        args_kernels : Sequence[Any]
            Input of the benchmarked functions. The element `args_kernels[i]` corresponds to the free parameter `x_vals[i]`.
        kernels : Sequence[Any]
            Benchmarked functions.
        xlabel : str
            Label of the free parameter.
        labels : Sequence[str]
            Labels of the benchmarked functions.
        fname : str
            Filename to store the benchmark results without extension.
        fits : Sequence[tuple[str, int]] | None
            Optional (defaults to `None`). List of fitting instructions (it must have the same length as the number of benchmarked functions).
            An element of the list is of the form `(fit_type, xmin)`, where `fit_type` is a string indicating the fitting function and `xmin` is the inimum value of `x_vals` included in the fit.
            Currently, only `fit_type == "powerlaw"`" is supported.
        title : str | None
            Optional (defaults to `None`). Title of th output plot.
        setup : Callable
            See Notes.

    Notes
    -----
    The function `:func: perfplot.bench` takes as argument an array with the free parameters (`n_vals`) and function (`setup`) which takes as argument an element of `n_vals` and outputs the corresponding input for the benchmarked functions (`kernels`).
    Here, we store data in two sorted lists (`x_vals` and `args_kernels`). The method `:func: PerfSpecs._setup` builds the setup function from these two lists.
    """

    def __init__(
        self,
        x_vals: Sequence[int],
        args_kernels: Sequence[Any],
        kernels: Sequence[Callable],
        xlabel: str,
        labels: Sequence[str],
        fname: str,
        fits: Sequence[tuple[str, int]] | None = None,
        title: str | None = None,
    ) -> None:
        x_vals_sorted, args_kernels_sorted = zip(
            *sorted(zip(x_vals, args_kernels))
        )  # Ensure `x_vals` are sorted in ascending order.

        self.x_vals = x_vals_sorted
        self.args_kernels = args_kernels_sorted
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
    """Perform benchmark analysis.

    Parameters
    ----------
    ps : PerfSpecs
        Object containing the specifations of the benchmark run.
    show : bool
        Flag for showing the plot output in run time (optional, defaults to `False`).

    Notes
    -----
        - The object containing the benchmark results and the benchmark plot are stored in a `.pkl` and a `.png` files, respectively.
        - If the file exists (from a previous run), the benchmark is not run and the `PerfplotData` data object is loaded from the file instead.
    """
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
    """Plot benchmark data.

    Parameters
    ----------
    ps : PerfSpecs
        Object containing the specifations of the benchmark run.
    perf_out : PerfplotData
        Object containing the benchmark results
    show : bool
        Flag for showing the plot output in run time (optional, defaults to `False`).
    """
    plt.style.use("default")
    palette = mcolors.TABLEAU_COLORS.values()

    x_vals, y_vals = perf_out.n_range, perf_out.timings_s

    labels = ps.labels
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


def _fit_powerlaw(
    xs: Sequence[int], ys: Sequence[float], x_min: int
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None:
    """Do fit to power law.

    Parameters
    ----------
    xs : Sequence[int]
        x-values to fit.
    ys : Sequence[float]
        y-values to fit.
    x_min : int
        Minimum value of `x` included in the fit.

    Returns
    -------
    popt : array
        Optimal values for the fit parameters.
    x_ref : array
        Reference x values.
    y_ref : array
        Fitted y values.
    """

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
    return None
