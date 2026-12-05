import numpy as np
import pytest

import tis.physics.shared.cts_spatial_inference as spatial


def _geometry(n_frequency=8):
    records = []
    for _ in range(n_frequency):
        samples = []
        for i, weight in enumerate((0.2, 0.5, 0.3)):
            samples.append({
                "sample_id": f"node-{i}", "sample_weight": weight,
                "incident_direction": [1.0, 0.0, 0.0],
                "scattered_direction": [0.0, 1.0, 0.0],
                "magnetic_field_T": [0.0, 0.0, 1.0],
                "scattering_location_m": [float(i), 0.0, 0.0],
            })
        records.append({"beam_overlap_relative": 1.0, "scattering_samples": samples})
    return {"frequency_resolved_geometry": records}


def _kwargs():
    return {
        "electron_density_m3": 2e19, "electron_temperature_eV": 1000.0,
        "ion_temperature_eV": 500.0,
        "ion_species": [{"name": "D", "charge_state": 1, "mass_amu": 2.0}],
        "ion_fractions": [1.0], "magnetic_field_T": [0.0, 0.0, 1.0],
        "incident_polarization": [0.0, 1.0, 0.0],
        "scattered_polarization": [1.0, 0.0, 0.0],
    }


def test_spatial_full_em_inverse_uses_local_profiles_and_full_covariance(monkeypatch):
    frequency = np.linspace(-3e6, 3e6, 8)
    truth_ne = np.array([0.8, 1.0, 1.2])
    truth_te = np.array([1.1, 1.0, 0.9])

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, geometry, **kwargs):
        values = np.zeros(len(frequency_shift_Hz))
        for j, record in enumerate(geometry["frequency_resolved_geometry"]):
            samples = record["scattering_samples"]
            values[j] = sum(
                s["sample_weight"] * (
                    2.0 * s["electron_density_relative"]
                    + 0.7 * s["electron_temperature_relative"]
                ) for s in samples
            ) * (1.0 + 0.02 * j)
        return {"spectral_density": values}

    monkeypatch.setattr(spatial, "full_em_cts_spectral_density", fake_forward)
    geometry = _geometry()
    for record in geometry["frequency_resolved_geometry"]:
        for i, sample in enumerate(record["scattering_samples"]):
            sample["electron_density_relative"] = truth_ne[i]
            sample["electron_temperature_relative"] = truth_te[i]
    measured = fake_forward(frequency, 140e9, geometry)["spectral_density"]
    # Start at a uniform profile; a weak smoothness prior keeps the inverse stable.
    result = spatial.analyze_full_em_cts_spatial_profiles(
        frequency, measured, probe_frequency_Hz=140e9,
        scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
        spectral_covariance=np.eye(8) * 1e-4, background_mode="zero",
        fit_electron_density_profile=True,
        fit_electron_temperature_profile=True,
        initial_profiles={
            "electron_density_relative": np.ones(3),
            "electron_temperature_relative": np.ones(3),
        },
        regularization_strength=1e-8, profile_bounds_relative=(0.05, 20.0), max_nfev=100,
    )
    assert result["forward_model_evaluations_use_local_full_em_kinetics"] is True
    assert result["profiles_relative_to_reference"]["electron_density_relative"].shape == (3,)
    assert result["profiles_relative_to_reference"]["electron_temperature_relative"].shape == (3,)
    assert result["spectral_covariance"].shape == (8, 8)
    assert result["parameter_order"][0] == {
        "parameter": "electron_density_relative", "sample_id": "node-0"
    }


def test_spatial_full_em_inverse_rejects_unstable_node_identity():
    geometry = _geometry()
    geometry["frequency_resolved_geometry"][1]["scattering_samples"][0]["sample_id"] = "renamed"
    with pytest.raises(ValueError, match="same scattering sample_id set"):
        spatial._geometry_nodes(geometry, 8)


def test_spatial_full_em_inverse_requires_positive_regularization():
    with pytest.raises(ValueError, match="at least one positive"):
        spatial.analyze_full_em_cts_spatial_profiles(
            np.linspace(-1, 1, 8), np.ones(8), probe_frequency_Hz=140e9,
            scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
            signal_uncertainty=np.ones(8), regularization_strength=0.0, profile_bounds_relative=(0.05, 20.0),
        )



def test_spatial_inverse_is_registered_in_dispatcher_and_dashboard():
    from tokamak_analysis.cts_analysis import analyze_cts_spectrum_model
    from tokamak_analysis.analysis_registry import get_analysis
    from pathlib import Path
    import inspect
    import tokamak_analysis.cts_spatial_inference as spatial

    assert callable(spatial.analyze_full_em_cts_spatial_profiles)
    assert "forward_model_kwargs" in inspect.signature(
        spatial.analyze_full_em_cts_spatial_profiles
    ).parameters
    contract = get_analysis(30)["execution_contract"]
    modes = {item["name"] for item in contract["workflow_modes"]}
    assert "spatially_varying_magnetized_full_electromagnetic_cts_profile_inverse" in modes
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert "full_em_spatial_profiles" in app
    assert "run_cts_spatial_profiles" in app
    assert "profile_solution_status" in app
    assert "profile_uncertainty_status" in app
    assert "optimizer did not converge" in app
    assert callable(analyze_cts_spectrum_model)


def test_spatial_full_em_inverse_reports_regularization_choice_sensitivity(monkeypatch):
    frequency = np.linspace(-3e6, 3e6, 8)

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, geometry, **kwargs):
        values = []
        for j, record in enumerate(geometry["frequency_resolved_geometry"]):
            values.append(sum(
                sample["sample_weight"] * sample["electron_density_relative"]
                for sample in record["scattering_samples"]
            ) * (1.0 + 0.1*j))
        return {"spectral_density": np.asarray(values)}

    monkeypatch.setattr(spatial, "full_em_cts_spectral_density", fake_forward)
    result = spatial.analyze_full_em_cts_spatial_profiles(
        frequency, np.ones(8), probe_frequency_Hz=140e9,
        scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
        signal_uncertainty=np.ones(8), background_mode="zero", fit_electron_density_profile=True,
        fit_electron_temperature_profile=False, regularization_strength=0.2, profile_bounds_relative=(0.05, 20.0),
        regularization_sensitivity_strengths=[0.1, 0.2, 1.0],
        max_nfev=40,
    )
    sensitivity = result["regularization_sensitivity"]
    assert sensitivity["regularization_strengths"].shape == (3,)
    assert sensitivity["profiles_relative_to_reference"]["electron_density_relative"].shape == (3, 3)
    assert sensitivity["measurement_covariance_unchanged"] is True
    assert "not measurement uncertainty" in sensitivity["interpretation"]


def test_regularization_cannot_create_full_em_profile_identifiability(monkeypatch):
    frequency = np.linspace(-3e6, 3e6, 8)
    coordinate = np.linspace(-1.0, 1.0, frequency.size)

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, geometry, **kwargs):
        profiles = np.asarray([
            sample["electron_density_relative"]
            for sample in geometry["frequency_resolved_geometry"][0]["scattering_samples"]
        ])
        # The measured spectrum sees only the profile mean and one slope
        # combination.  The second-difference penalty supplies the remaining
        # curvature direction, but that is prior information, not data.
        mean = float(np.mean(profiles))
        slope = float(profiles[-1] - profiles[0])
        return {"spectral_density": mean + slope * coordinate}

    monkeypatch.setattr(spatial, "full_em_cts_spectral_density", fake_forward)
    truth_geometry = _geometry()
    for i, sample in enumerate(
        truth_geometry["frequency_resolved_geometry"][0]["scattering_samples"]
    ):
        sample["electron_density_relative"] = (0.8, 1.0, 1.2)[i]
    measured = fake_forward(frequency, 140e9, truth_geometry)["spectral_density"]

    result = spatial.analyze_full_em_cts_spatial_profiles(
        frequency, measured, probe_frequency_Hz=140e9,
        scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
        signal_uncertainty=np.full(frequency.size, 0.01), background_mode="zero",
        fit_electron_density_profile=True,
        fit_electron_temperature_profile=False,
        regularization_strength=0.5, profile_bounds_relative=(0.05, 20.0),
        max_nfev=100,
    )

    identifiability = result["profile_identifiability"]
    assert identifiability["data_only_jacobian_rank"] == 2
    assert identifiability["augmented_jacobian_rank"] == 3
    assert identifiability["regularization_contributed_to_identifiability"] is True
    assert identifiability["locally_identifiable"] is False
    assert result["profile_covariance_relative"] is None
    assert result["log_profile_covariance"] is None


def test_spatial_profile_data_only_identifiability_contract_is_registered_and_exposed():
    import json
    from pathlib import Path
    from tokamak_analysis.analysis_registry import get_analysis

    entry = get_analysis(30)
    mode = next(
        item for item in entry["execution_contract"]["workflow_modes"]
        if item["name"] == "spatially_varying_magnetized_full_electromagnetic_cts_profile_inverse"
    )
    assert any("data-only spectral Jacobian" in item for item in mode["outputs"])
    assert any("regularization rows cannot establish data identifiability" in item for item in mode["outputs"])

    root = json.loads(Path("DIAGNOSTIC_REGISTRY.json").read_text(encoding="utf-8"))
    packaged = json.loads(Path("tis/data/DIAGNOSTIC_REGISTRY.json").read_text(encoding="utf-8"))
    for registry in (root, packaged):
        cts = next(item for item in registry if item["diagnostic"] == "Collective Thomson / coherent scattering (CTS)")
        input_names = {
            item["name"] for item in cts["execution_contract"]["input_specs"]
        }
        assert "geometry_ensemble" in input_names
        assert "model_discrepancy_covariance" in input_names
        output_names = {
            item["name"] for item in cts["execution_contract"]["output_specs"]
        }
        assert {
            "profile_data_only_jacobian_rank",
            "profile_augmented_jacobian_rank",
            "regularization_contributed_to_identifiability",
            "profile_solution_status",
            "profile_uncertainty_status",
        } <= output_names
        profile_mode = next(
            item for item in cts["execution_contract"]["workflow_modes"]
            if item["name"] == "spatially_varying_magnetized_full_electromagnetic_cts_profile_inverse"
        )
        assert any("data-only spectral Jacobian" in item for item in profile_mode["outputs"])
        assert any("model_discrepancy_covariance" in item for item in profile_mode["inputs"])
        geometry_mode = next(
            item for item in cts["execution_contract"]["workflow_modes"]
            if item["name"] == "full_forward_ray_geometry_uncertainty"
        )
        assert any("geometry_ensemble JSON array" in item for item in geometry_mode["inputs"])
        assert "Dashboard accepts a precomputed JSON ensemble" in geometry_mode["scope"]

    app = Path("app.py").read_text(encoding="utf-8")
    assert "cts_geometry_ensemble_upload" in app
    assert "cts_geometry_mc_samples" in app
    assert "cts_spatial_model_discrepancy" in app
    assert "model_discrepancy_covariance" in app
    assert "propagate_full_em_cts_ray_geometry_uncertainty(" in app


def test_spatial_full_em_inverse_requires_explicit_profile_bounds_and_regularization():
    base = dict(
        frequency_shift_Hz=np.linspace(-1.0, 1.0, 8), measured_spectrum=np.ones(8),
        probe_frequency_Hz=140e9, scattering_geometry=_geometry(),
        forward_model_kwargs=_kwargs(), signal_uncertainty=np.ones(8), background_mode="zero",
    )
    with pytest.raises(ValueError, match="profile_bounds_relative must be supplied explicitly"):
        spatial.analyze_full_em_cts_spatial_profiles(
            **base, regularization_strength=0.1
        )
    with pytest.raises(ValueError, match="regularization_strength must be supplied explicitly"):
        spatial.analyze_full_em_cts_spatial_profiles(
            **base, profile_bounds_relative=(0.05, 20.0)
        )


def test_spatial_full_em_inverse_requires_explicit_background_state():
    base = dict(
        frequency_shift_Hz=np.linspace(-1.0, 1.0, 8), measured_spectrum=np.ones(8),
        probe_frequency_Hz=140e9, scattering_geometry=_geometry(),
        forward_model_kwargs=_kwargs(), signal_uncertainty=np.ones(8),
        regularization_strength=0.1, profile_bounds_relative=(0.05, 20.0),
    )
    with pytest.raises(ValueError, match="background_mode must be explicitly set"):
        spatial.analyze_full_em_cts_spatial_profiles(**base)
    with pytest.raises(ValueError, match="fixed_background_spectrum is required"):
        spatial.analyze_full_em_cts_spatial_profiles(**base, background_mode="spectrum")
    with pytest.raises(ValueError, match="must be omitted"):
        spatial.analyze_full_em_cts_spatial_profiles(
            **base, background_mode="zero", fixed_background_spectrum=np.zeros(8)
        )



def test_spatial_full_em_inverse_adds_model_discrepancy_covariance_once(monkeypatch):
    frequency = np.linspace(-3e6, 3e6, 8)

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, geometry, **kwargs):
        return {"spectral_density": np.ones(len(frequency_shift_Hz))}

    monkeypatch.setattr(spatial, "full_em_cts_spectral_density", fake_forward)
    measurement = np.eye(8) * 0.04
    discrepancy = np.eye(8) * 0.01
    result = spatial.analyze_full_em_cts_spatial_profiles(
        frequency, np.ones(8), probe_frequency_Hz=140e9,
        scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
        spectral_covariance=measurement,
        model_discrepancy_covariance=discrepancy,
        background_mode="zero", fit_electron_density_profile=True,
        fit_electron_temperature_profile=False,
        regularization_strength=0.1, profile_bounds_relative=(0.05, 20.0),
        max_nfev=20,
    )
    np.testing.assert_allclose(result["measurement_spectral_covariance"], measurement)
    np.testing.assert_allclose(result["model_discrepancy_covariance"], discrepancy)
    np.testing.assert_allclose(result["spectral_covariance"], measurement + discrepancy)
    assert result["spectral_covariance_status"] == (
        "measurement_covariance_plus_independent_model_discrepancy"
    )


def test_spatial_full_em_inverse_rejects_indefinite_model_discrepancy(monkeypatch):
    frequency = np.linspace(-3e6, 3e6, 8)
    discrepancy = np.eye(8)
    discrepancy[0, 0] = -0.1

    with pytest.raises(ValueError, match="positive semidefinite"):
        spatial.analyze_full_em_cts_spatial_profiles(
            frequency, np.ones(8), probe_frequency_Hz=140e9,
            scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
            signal_uncertainty=np.ones(8),
            model_discrepancy_covariance=discrepancy,
            background_mode="zero", regularization_strength=0.1,
            profile_bounds_relative=(0.05, 20.0),
        )


def test_spatial_full_em_inverse_requires_unit_column_sum_response():
    frequency = np.linspace(-3e6, 3e6, 8)
    with pytest.raises(ValueError, match="columns must already sum to one"):
        spatial.analyze_full_em_cts_spatial_profiles(
            frequency, np.ones(8), probe_frequency_Hz=140e9,
            scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
            signal_uncertainty=np.ones(8), instrument_response=0.9*np.eye(8),
            background_mode="zero", regularization_strength=0.1,
            profile_bounds_relative=(0.05, 20.0),
        )


def test_spatial_profile_regularization_mapping_must_cover_each_active_profile():
    base = dict(
        frequency_shift_Hz=np.linspace(-1.0, 1.0, 8), measured_spectrum=np.ones(8),
        probe_frequency_Hz=140e9, scattering_geometry=_geometry(),
        forward_model_kwargs=_kwargs(), signal_uncertainty=np.ones(8),
        background_mode="zero", profile_bounds_relative=(0.05, 20.0),
        fit_electron_density_profile=True, fit_electron_temperature_profile=True,
        fit_ion_temperature_profile=False,
    )
    with pytest.raises(ValueError, match="must explicitly define every fitted profile"):
        spatial.analyze_full_em_cts_spatial_profiles(
            **base, regularization_strength={"electron_density_relative": 0.1}
        )
    with pytest.raises(ValueError, match="profiles that are not fitted"):
        spatial.analyze_full_em_cts_spatial_profiles(
            **base, regularization_strength={
                "electron_density_relative": 0.1,
                "electron_temperature_relative": 0.1,
                "ion_temperature_relative": 0.1,
            }
        )


@pytest.mark.parametrize("bounds", [(True, 20.0), ("0.05", 20.0), [0.05, 20.0, 30.0]])
def test_spatial_profile_bounds_reject_boolean_string_and_wrong_shape(bounds):
    with pytest.raises(ValueError, match="profile_bounds_relative must be a real numeric"):
        spatial.analyze_full_em_cts_spatial_profiles(
            np.linspace(-1.0, 1.0, 8), np.ones(8), probe_frequency_Hz=140e9,
            scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
            signal_uncertainty=np.ones(8), background_mode="zero",
            regularization_strength=0.1, profile_bounds_relative=bounds,
        )


@pytest.mark.parametrize("strength", [True, "0.1", np.nan, -0.1])
def test_spatial_regularization_strength_rejects_non_numeric_or_invalid_values(strength):
    with pytest.raises(ValueError, match="regularization strength"):
        spatial.analyze_full_em_cts_spatial_profiles(
            np.linspace(-1.0, 1.0, 8), np.ones(8), probe_frequency_Hz=140e9,
            scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
            signal_uncertainty=np.ones(8), background_mode="zero",
            regularization_strength=strength, profile_bounds_relative=(0.05, 20.0),
        )


def test_spatial_full_em_cts_inverse_is_exposed_through_product_dispatcher(monkeypatch):
    import tis.products.thomson.physics.cts_full_physics as product_physics
    from tis.products.thomson.api import run_advanced_physics

    captured = {}
    sentinel = {"profiles_relative_to_reference": {"electron_density_relative": np.ones(3)}}

    def fake_solver(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(
        product_physics, "analyze_full_em_cts_spatial_profiles", fake_solver
    )
    assert "cts_full_em_spatial_profiles" in product_physics.ADVANCED_THOMSON_PHYSICS_MODELS
    assert "analyze_full_em_cts_spatial_profiles" in product_physics.__all__
    frequency = np.linspace(-3e6, 3e6, 8)
    spectrum = np.ones(8)
    result = run_advanced_physics(
        "cts_full_em_spatial_profiles",
        frequency,
        spectrum,
        probe_frequency_Hz=140e9,
        profile_bounds_relative=(0.1, 10.0),
    )
    assert result["profiles_relative_to_reference"] is sentinel["profiles_relative_to_reference"]
    assert result["public_physics_entrypoint"] == "cts_full_em_spatial_profiles"
    np.testing.assert_array_equal(captured["args"][0], frequency)
    np.testing.assert_array_equal(captured["args"][1], spectrum)
    assert captured["kwargs"]["profile_bounds_relative"] == (0.1, 10.0)


def test_spatial_profile_covariance_is_withheld_when_optimizer_does_not_converge(monkeypatch):
    from types import SimpleNamespace

    frequency = np.linspace(-3e6, 3e6, 8)

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, geometry, **kwargs):
        profile = np.asarray([
            sample["electron_density_relative"]
            for sample in geometry["frequency_resolved_geometry"][0]["scattering_samples"]
        ])
        return {"spectral_density": np.full(len(frequency_shift_Hz), np.mean(profile))}

    def failed_optimizer(fun, x0, **kwargs):
        # A full-rank local Jacobian must not promote a failed fit to a solution.
        return SimpleNamespace(
            x=np.asarray(x0, dtype=float),
            jac=np.eye(len(x0) + 1, len(x0)),
            success=False,
            message="maximum function evaluations exceeded",
        )

    monkeypatch.setattr(spatial, "full_em_cts_spectral_density", fake_forward)
    monkeypatch.setattr(spatial, "least_squares", failed_optimizer)
    result = spatial.analyze_full_em_cts_spatial_profiles(
        frequency, np.ones(8), probe_frequency_Hz=140e9,
        scattering_geometry=_geometry(), forward_model_kwargs=_kwargs(),
        signal_uncertainty=np.ones(8), background_mode="zero",
        fit_electron_density_profile=True,
        fit_electron_temperature_profile=False,
        fit_ion_temperature_profile=False,
        regularization_strength=0.1, profile_bounds_relative=(0.05, 20.0),
    )

    assert result["optimizer_success"] is False
    assert result["profile_solution_status"] == "nonconverged_optimizer_candidate_only"
    assert result["profile_uncertainty_status"] == "withheld_optimizer_not_converged"
    assert result["profile_covariance_relative"] is None
    assert result["log_profile_covariance"] is None
