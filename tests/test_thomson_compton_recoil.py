import numpy as np
import pytest

from tis.products.thomson.physics.thomson_scattering import (
    thomson_compton_recoil_diagnostic,
)
from tis.products.thomson.physics.thomson_workflow import (
    _attach_compton_recoil_diagnostic,
)


def test_compton_recoil_matches_compton_wavelength_relation_at_right_angle():
    result = thomson_compton_recoil_diagnostic(532.0, np.pi / 2.0)

    expected_compton_wavelength_nm = 0.00242631023867
    assert result["compton_wavelength_shift_nm_stationary_electron"] == pytest.approx(
        expected_compton_wavelength_nm, rel=2e-10
    )
    assert result["dimensionless_recoil_parameter"] == pytest.approx(
        expected_compton_wavelength_nm / 532.0, rel=2e-10
    )
    x = result["dimensionless_recoil_parameter"]
    assert result["stationary_electron_scattered_to_incident_photon_energy_ratio"] == pytest.approx(
        1.0 / (1.0 + x), rel=1e-14
    )


def test_recoil_parameter_scales_inversely_with_laser_wavelength():
    short = thomson_compton_recoil_diagnostic(400.0, np.pi / 2.0)
    long = thomson_compton_recoil_diagnostic(800.0, np.pi / 2.0)

    assert long["compton_wavelength_shift_nm_stationary_electron"] == pytest.approx(
        short["compton_wavelength_shift_nm_stationary_electron"]
    )
    assert long["dimensionless_recoil_parameter"] == pytest.approx(
        0.5 * short["dimensionless_recoil_parameter"]
    )


@pytest.mark.parametrize(
    "wavelength, angle",
    [(0.0, np.pi / 2.0), (-532.0, np.pi / 2.0), (532.0, 0.0),
     (532.0, np.pi), (532.0, np.nan), (np.inf, np.pi / 2.0)],
)
def test_recoil_diagnostic_rejects_nonphysical_inputs(wavelength, angle):
    with pytest.raises(ValueError):
        thomson_compton_recoil_diagnostic(wavelength, angle)


def test_analysis_one_workflow_exposes_recoil_without_changing_fit_result():
    fit = {"electron_temperature_eV": 12.0, "fit_status": "success"}
    result = _attach_compton_recoil_diagnostic(fit, 532.0, np.pi / 2.0)

    assert result["electron_temperature_eV"] == 12.0
    assert result["fit_status"] == "success"
    assert result["thomson_compton_recoil_diagnostic"]["dimensionless_recoil_parameter"] > 0.0
    assert "thomson_compton_recoil_diagnostic" not in fit


def test_recoil_diagnostic_is_omitted_when_geometry_is_not_supplied():
    fit = {"electron_temperature_eV": 12.0}

    assert _attach_compton_recoil_diagnostic(fit, 532.0, None) is fit



def test_canonical_analysis_one_path_attaches_recoil_diagnostic(monkeypatch):
    import tis.physics.shared.thomson_inference as shared_inference
    from tis.products.thomson.physics.thomson_workflow import analyze_thomson_spectra

    monkeypatch.setattr(
        shared_inference,
        "analyze_thomson_spectra",
        lambda *args, **kwargs: {"electron_temperature_eV": 8.0},
    )
    result = analyze_thomson_spectra(
        np.linspace(526.0, 538.0, 21),
        np.ones(21),
        laser_wavelength_nm=532.0,
        scattering_angle_rad=np.pi / 2.0,
    )

    assert result["analysis_id"] == 1
    assert result["electron_temperature_eV"] == 8.0
    assert result["thomson_compton_recoil_diagnostic"]["photon_energy_eV"] > 0.0
