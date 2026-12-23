from __future__ import annotations

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.pdk import get_layer_stack
from gdsfactory.technology import LayerStack

from gplugins.emepy import EMEPy

INDICES = {"si": 3.4757, "sio2": 1.444}


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    gf.gpdk.get_generic_pdk().activate()


def get_stack(sidewall_angle: float = 0) -> LayerStack:
    """The layers MEOW's tests use. Vertical walls are faster to solve."""
    layers = {
        name: get_layer_stack().layers[name].model_copy(deep=True)
        for name in ("slab90", "core", "box", "clad")
    }
    layers["core"].sidewall_angle = sidewall_angle
    return LayerStack(layers=layers)


def test_taper_sparameters_and_cache(tmp_path) -> None:
    settings = dict(
        component=gf.components.taper(length=2, width1=0.5, width2=0.8),
        layer_stack=get_stack(),
        material_indices=INDICES,
        dirpath=tmp_path,
    )
    simulation = EMEPy(**settings)
    sp = simulation.compute_sparameters()
    assert set(sp) == {"o1@0,o1@0", "o1@0,o2@0", "o2@0,o1@0", "o2@0,o2@0"}
    assert abs(sp["o1@0,o2@0"]) ** 2 > 0.98
    assert abs(sp["o1@0,o1@0"]) < 0.05
    np.testing.assert_allclose(sp["o1@0,o2@0"], sp["o2@0,o1@0"], atol=1e-6)

    loaded = EMEPy(**settings)
    assert loaded.filepath == simulation.filepath and loaded.filepath.exists()
    stored = loaded.compute_sparameters()
    assert loaded.results is None
    for key, value in sp.items():
        np.testing.assert_array_equal(stored[key], value)
    # Only the index differs, which must not reuse the stored result.
    other = EMEPy(**settings | dict(material_indices={"si": 3.4, "sio2": 1.444}))
    assert other.filepath != simulation.filepath


def test_wavelengths(tmp_path) -> None:
    wavelengths = [1.5, 1.6]
    sp = EMEPy(
        component=gf.components.straight(length=3),
        layer_stack=get_stack(),
        wavelength=wavelengths,
        material_indices=INDICES,
        dirpath=tmp_path,
    ).compute_sparameters()
    np.testing.assert_array_equal(sp["wavelengths"], wavelengths)
    assert sp["o1@0,o2@0"].shape == (2,)
    np.testing.assert_allclose(abs(sp["o1@0,o2@0"]) ** 2, 1, atol=1e-3)
    assert abs(np.angle(sp["o1@0,o2@0"][0] / sp["o1@0,o2@0"][1])) > 0.1


def test_four_port_coupler(tmp_path) -> None:
    sp = EMEPy(
        component=gf.components.coupler_straight(length=5, gap=0.3),
        layer_stack=get_stack(),
        material_indices=INDICES,
        tolerance=0.02,
        dirpath=tmp_path,
    ).compute_sparameters()
    power = {key: abs(value) ** 2 for key, value in sp.items()}
    assert len(power) == 16
    assert power["o1@0,o3@0"] + power["o1@0,o4@0"] == pytest.approx(1, abs=0.02)
    # The component is symmetric, so both inputs split the same way.
    assert power["o1@0,o3@0"] == pytest.approx(power["o2@0,o4@0"], abs=0.02)


def test_stored_unconverged_result_warns(tmp_path) -> None:
    settings = dict(
        component=gf.components.taper(length=1, width1=0.5, width2=0.8),
        layer_stack=get_stack(),
        material_indices=INDICES,
        tolerance=1e-9,
        solver_options=dict(densities=(3, 4), min_slice=0.5),
        dirpath=tmp_path,
    )
    with pytest.warns(RuntimeWarning, match="uncertain"):
        EMEPy(**settings).compute_sparameters()
    with pytest.warns(UserWarning, match="no confirmed convergence"):
        EMEPy(**settings).compute_sparameters()


def test_approximate_method_reports_no_convergence(tmp_path) -> None:
    simulation = EMEPy(
        component=gf.components.straight(length=3),
        layer_stack=get_stack(),
        material_indices=INDICES,
        method="fd_modes",
        dirpath=tmp_path,
    )
    sp = simulation.compute_sparameters()
    assert abs(sp["o1@0,o2@0"]) ** 2 == pytest.approx(1, abs=0.01)
    assert simulation.sim_settings["converged"] is False


def test_sloped_sidewalls_and_plot(tmp_path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    simulation = EMEPy(
        component=gf.components.taper_strip_to_ridge(),
        layer_stack=get_stack(sidewall_angle=10),
        dirpath=tmp_path,
    )
    assert len(simulation.layouts[0].section(5.0).blocks) == 4
    assert simulation.plot_cross_section(5.0).get_title() == "x = 5 um"
    with pytest.raises(ValueError, match="outside"):
        simulation.plot_cross_section(50.0)


def test_unsupported_ports() -> None:
    with pytest.raises(ValueError, match="west or east"):
        EMEPy(component=gf.components.crossing())


def test_bend(tmp_path) -> None:
    bend = gf.components.bend_circular(radius=5, allow_min_radius_violation=True)
    settings = dict(layer_stack=get_stack(), material_indices=INDICES, dirpath=tmp_path)
    simulation = EMEPy(bend, path=gf.path.arc(radius=5, angle=90), **settings)
    # A silicon strip loses about 0.01 dB in this bend.
    sp = simulation.compute_sparameters()
    assert 0.99 < abs(sp["o1@0,o2@0"]) ** 2 < 0.9995
    assert EMEPy(bend, **settings).filepath != simulation.filepath
