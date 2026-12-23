"""Eigenmode expansion with EMEPy."""

from __future__ import annotations

import pathlib
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import emepy
import gdsfactory as gf
import numpy as np
import yaml
from emepy.layout import Layout, from_component
from gdsfactory import logger
from gdsfactory.config import PATH
from gdsfactory.pdk import get_layer_stack
from gdsfactory.technology import LayerStack
from gdsfactory.typings import ComponentSpec, PathType

from gplugins.common.utils.get_sparameters_path import (
    get_sparameters_path_emepy as get_sparameters_path,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class EMEPy:
    def __init__(
        self,
        component: ComponentSpec,
        layer_stack: LayerStack | None = None,
        wavelength: float | Sequence[float] = 1.55,
        num_modes: int = 1,
        cell_length: float = 0.5,
        tolerance: float = 0.01,
        method: Literal["vector", "fd_modes"] = "vector",
        material_indices: Mapping[str, float | Callable[[float], complex]]
        | None = None,
        sidewall_steps: int = 3,
        path: Any = None,
        solver_options: Mapping[str, Any] | None = None,
        dirpath: PathType | None = PATH.sparameters,
        filepath: PathType | None = None,
        overwrite: bool = False,
    ) -> None:
        """Computes multimode S-parameters for a gdsfactory component with EMEPy.

        The component can have any number of optical ports that face west or east,
        with all ports of a side at the same x position. A single waveguide with
        two ports can also bend, as in bend_euler.

        The solver refines its resolution, its window and the cell length until the
        power between every pair of ports changes by less than the tolerance.
        A warning is raised if that does not happen.

        Arguments:
            component: gdsfactory component.
            layer_stack: gdsfactory layer_stack. Defaults to the active PDK's.
            wavelength: in um. A sequence adds a wavelength axis to every S-parameter.
            num_modes: number of modes reported for each port.
            cell_length: longest uniform cell in um, before refinement.
            tolerance: largest accepted change in the power between any two ports.
            method: vector matches complete full-vector fields.
                fd_modes uses a few finite difference modes. It is faster for wide
                components and approximate, and never reports convergence.
            material_indices: refractive index, or function of wavelength in um, for
                each material name. Defaults to the active PDK's materials_index.
            sidewall_steps: number of steps used for sloped sidewalls.
            path: middle line of a bend, as a gdsfactory Path or a list of points.
                Defaults to reading it from the outline.
            solver_options: further options for emepy.layout.Layout.solve.
            dirpath: directory to store Sparameters.
            filepath: to store Sparameters in npz format.
                Defaults to dirpath/component_.npz.
            overwrite: overwrites stored Sparameter npz results.

        """
        component = gf.get_component(component)
        layer_stack = layer_stack or get_layer_stack()
        self.component = component
        self.layer_stack = layer_stack
        self.single = np.ndim(wavelength) == 0
        self.wavelengths = np.atleast_1d(np.asarray(wavelength, dtype=float))
        if self.wavelengths.ndim != 1 or not self.wavelengths.size:
            raise ValueError("wavelength must be a number or a non-empty sequence.")
        self.overwrite = overwrite
        self.solve_settings = dict(
            method=method,
            tolerance=tolerance,
            slice_length=cell_length,
            **(solver_options or {}),
        )
        self.layouts: list[Layout] = [
            from_component(
                component,
                layer_stack,
                wavelength=float(wl),
                indices=material_indices,
                port_modes=num_modes,
                sidewall_steps=sidewall_steps,
                path=path,
            )
            for wl in self.wavelengths
        ]
        self.results: list[emepy.Result] | None = None

        # Material functions have no stable name, so identify them by their values.
        indices = [
            {level.name: level.index for level in layout.levels}
            | {"background": layout.background}
            | {f"cladding{i}": b.index for i, b in enumerate(layout.cladding)}
            for layout in self.layouts
        ]
        settings = dict(
            wavelength=self.wavelengths.tolist(),
            num_modes=num_modes,
            sidewall_steps=sidewall_steps,
            indices=indices,
            path=None
            if path is None
            else np.asarray(getattr(path, "points", path)).tolist(),
            emepy_version=emepy.__version__,
            **self.solve_settings,
        )
        self.filepath = pathlib.Path(
            filepath
            or get_sparameters_path(
                component=component,
                dirpath=dirpath,
                layer_stack=layer_stack,
                **settings,
            )
        )
        self.filepath_sim_settings = self.filepath.with_suffix(".yml")
        self.sim_settings = settings | dict(
            layer_stack=layer_stack.to_dict(), component=component.to_dict()
        )

    def plot_cross_section(
        self, x: float, wavelength_index: int = 0, ax: Axes | None = None
    ) -> Axes:
        """Plots the refractive index of the cross-section that is solved at x.

        Args:
            x: position along the component in um.
            wavelength_index: which wavelength to take the indices at.
            ax: matplotlib axes.
        """
        import matplotlib.pyplot as plt

        layout = self.layouts[wavelength_index]
        start, end = layout.span
        if not start <= x <= end:
            raise ValueError(f"x={x} is outside the component, from {start} to {end}.")
        section = layout.section(min(max(x, start + 1e-4), end - 1e-4))
        geometry = [level.geometry.bounds for level in layout.levels]
        low, high = min(b[1] for b in geometry), max(b[3] for b in geometry)
        if layout.curve is not None:  # y is then the distance from the middle line
            low, high = -2.0, 2.0
        y = np.linspace(low, high, 401)
        zmin = min(level.zmin for level in layout.levels) - 0.5
        zmax = max(level.zmax for level in layout.levels) + 0.5
        z = np.linspace(zmin, zmax, 201)
        ax = ax or plt.gca()
        image = ax.pcolormesh(y, z, section.average_index(y, z).T, cmap="Greys")
        ax.figure.colorbar(image, ax=ax, label="Refractive index")
        ax.set(xlabel="y (um)", ylabel="z (um)", title=f"x = {x:g} um")
        return ax

    def compute_sparameters(self) -> dict[str, np.ndarray]:
        """Returns Sparameters using EME, with keys such as o1@0,o2@0.

        With several wavelengths, each entry is an array and wavelengths is added.
        """
        if self.filepath.exists() and not self.overwrite:
            logger.info(f"Simulation loaded from {self.filepath!r}")
            with np.load(self.filepath) as data:
                sp = dict(data)
            self._warn_if_stored_result_is_unconverged()
            return sp

        start = time.time()
        self.results = [layout.solve(**self.solve_settings) for layout in self.layouts]
        elapsed = time.time() - start

        ports = self.results[0].ports
        if any(result.ports != ports for result in self.results):
            raise ValueError("The guided modes at the ports change with wavelength.")
        s = np.stack([result.s for result in self.results], axis=-1)
        sp = {
            f"{source},{out}": s[j, i, 0] if self.single else s[j, i]
            for i, source in enumerate(ports)
            for j, out in enumerate(ports)
        }
        if not self.single:
            sp["wavelengths"] = self.wavelengths

        self.filepath.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(self.filepath, **sp)
        self.sim_settings.update(
            converged=all(result.converged for result in self.results),
            uncertainty=[float(result.uncertainty) for result in self.results],
            compute_time_seconds=elapsed,
            compute_time_minutes=elapsed / 60,
        )
        self.filepath_sim_settings.write_text(yaml.dump(self.sim_settings))
        logger.info(f"Write simulation results to {self.filepath!r}")
        logger.info(f"Write simulation settings to {self.filepath_sim_settings!r}")
        return {key: np.asarray(value) for key, value in sp.items()}

    def _warn_if_stored_result_is_unconverged(self) -> None:
        if not self.filepath_sim_settings.exists():
            return
        # The settings hold layer stacks with python tuples, so read two lines only.
        text = self.filepath_sim_settings.read_text()
        if "\nconverged: false" in f"\n{text}":
            warnings.warn(
                f"The stored result has no confirmed convergence. See {self.filepath_sim_settings}",
                stacklevel=3,
            )


if __name__ == "__main__":
    gf.gpdk.get_generic_pdk().activate()
    simulation = EMEPy(gf.components.mmi1x2(), wavelength=1.55)
    sp = simulation.compute_sparameters()
    print({key: abs(value) ** 2 for key, value in sp.items()})
