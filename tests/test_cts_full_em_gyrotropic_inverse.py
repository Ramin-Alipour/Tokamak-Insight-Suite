import numpy as np

import tis.physics.shared.cts_full_em as full_em
from tokamak_analysis.cts_analysis import analyze_cts_spectrum_model


def test_full_em_gyrotropic_electron_shape_inverse_calls_relativistic_forward(monkeypatch):
    rng = np.random.default_rng(31)
    p_perp = np.linspace(1e-22, 4e-22, 4)
    p_parallel = np.linspace(-3e-22, 3e-22, 4)
    n_voxel = p_perp.size*p_parallel.size
    frequency = np.linspace(-2e9, 2e9, 24)
    kernel = rng.uniform(0.1, 1.0, size=(frequency.size, n_voxel))
    def cell_widths(axis):
        edges = np.empty(axis.size + 1)
        edges[1:-1] = 0.5 * (axis[:-1] + axis[1:])
        edges[0] = axis[0] - 0.5 * (axis[1] - axis[0])
        edges[-1] = axis[-1] + 0.5 * (axis[-1] - axis[-2])
        return np.diff(edges)
    weights = 2*np.pi*p_perp[:,None]*cell_widths(p_perp)[:,None]*cell_widths(p_parallel)[None,:]
    truth = np.arange(1, n_voxel+1, dtype=float).reshape(4,4)
    truth /= np.sum(truth*weights)
    measured = 250.0*(kernel@truth.ravel()) + 0.03

    def fake_forward(frequency_shift_Hz, probe_frequency_Hz, scattering_geometry, **kwargs):
        distribution = kwargs["electron_distribution"]["distribution_kg_m_s_inverse3"]
        return {"spectral_density": kernel@np.asarray(distribution).ravel()}

    monkeypatch.setattr(full_em, "full_em_cts_spectral_density", fake_forward)
    result = analyze_cts_spectrum_model(
        model="full_em_gyrotropic_vdf_shape",
        frequency_shift_Hz=frequency, measured_spectrum=measured,
        probe_frequency_Hz=140e9,
        scattering_geometry={"incident_direction": [1,0,0], "scattered_direction": [0,1,0]},
        population_kind="electron",
        p_perpendicular_kg_m_s=p_perp,
        p_parallel_kg_m_s=p_parallel,
        initial_distribution_kg_m_s_inverse3=np.ones((4,4)),
        electron_density_m3=2e19, electron_temperature_eV=1000.0,
        ion_temperature_eV=500.0,
        ion_species=[{"name":"D+","charge_state":1,"mass_amu":2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0,0,2.0],
        incident_polarization=[0,1,0], scattered_polarization=[1,0,0],
        instrument_response=np.eye(frequency.size),
        regularization_matrix=np.diff(np.eye(n_voxel), n=2, axis=0),
        regularization_strength=1e-5,
        electron_flow_projection_m_s=0.0,
        max_nfev=300,
    )
    assert result["population_kind"] == "electron"
    if result["distribution_kg_m_s_inverse3"] is not None:
        assert result["distribution_kg_m_s_inverse3"].shape == (4,4)
    assert result["regularized_candidate_distribution_kg_m_s_inverse3"].shape == (4,4)
    assert np.all(result["regularized_candidate_distribution_kg_m_s_inverse3"] >= 0)
    assert np.isclose(np.sum(result["regularized_candidate_distribution_kg_m_s_inverse3"]*weights), 1.0)
    assert result["bulk_plasma_and_geometry_fixed"] is True

    from tokamak_analysis.cts_full_em import C, ME
    candidate = result["regularized_candidate_distribution_kg_m_s_inverse3"]
    momentum = np.sqrt(p_perp[:, None]**2 + p_parallel[None, :]**2)
    gamma = np.sqrt(1.0 + (momentum / (ME*C))**2)
    velocity_parallel = p_parallel[None, :] / (gamma*ME)
    expected_candidate_mean = float(np.sum(candidate*weights*velocity_parallel))
    assert np.isclose(result["electron_parallel_mean_velocity_candidate_m_s"], expected_candidate_mean, rtol=1e-12, atol=1e-9)
    assert result["electron_parallel_velocity_definition"].startswith("integral(")
    if result["distribution_kg_m_s_inverse3"] is None:
        assert result["electron_parallel_mean_velocity_m_s"] is None
        assert result["electron_parallel_mean_velocity_status"] == "conditional_candidate_only_shape_not_identifiable"
    else:
        fitted = result["distribution_kg_m_s_inverse3"]
        expected_fitted_mean = float(np.sum(fitted*weights*velocity_parallel))
        assert np.isclose(result["electron_parallel_mean_velocity_m_s"], expected_fitted_mean, rtol=1e-12, atol=1e-9)
        assert result["electron_parallel_mean_velocity_status"] == "identified_from_fitted_gyrotropic_EVDF"

    from tokamak_analysis.cts_full_em import E_CHARGE
    velocity_perpendicular = p_perp[:, None] / (gamma*ME)
    kinetic_energy_eV = (gamma - 1.0)*ME*C**2/E_CHARGE
    expected_energy = float(np.sum(candidate*weights*kinetic_energy_eV))
    mean_parallel_velocity = float(np.sum(candidate * weights * velocity_parallel))
    beta_eckart = mean_parallel_velocity / C
    gamma_eckart = 1.0 / np.sqrt(1.0 - beta_eckart**2)
    energy_density_per_particle = float(np.sum(candidate * weights * gamma * ME * C**2))
    momentum_energy_flux_per_particle = float(C * np.sum(candidate * weights * p_parallel[None, :]))
    parallel_stress_per_particle = float(
        np.sum(candidate * weights * p_parallel[None, :] * velocity_parallel)
    )
    particle_frame_density_ratio = np.sqrt(1.0 - beta_eckart**2)
    expected_t_parallel = gamma_eckart**2 * (
        parallel_stress_per_particle
        - 2.0 * beta_eckart * momentum_energy_flux_per_particle
        + beta_eckart**2 * energy_density_per_particle
    ) / (particle_frame_density_ratio * E_CHARGE)
    uncentered_t_parallel = parallel_stress_per_particle / E_CHARGE
    assert not np.isclose(expected_t_parallel, uncentered_t_parallel, rtol=1e-5, atol=1e-8)
    expected_t_perpendicular = (
        0.5*np.sum(candidate*weights*p_perp[:, None]*velocity_perpendicular)
        / (particle_frame_density_ratio * E_CHARGE)
    )
    moments = result["population_relativistic_moments_candidate"]
    assert np.isclose(moments["mean_kinetic_energy_eV"], expected_energy, rtol=1e-12)
    assert np.isclose(moments["parallel_pressure_temperature_eV"], expected_t_parallel, rtol=1e-12)
    assert np.isclose(moments["perpendicular_pressure_temperature_eV"], expected_t_perpendicular, rtol=1e-12)
    assert np.isclose(
        moments["pressure_anisotropy_Tperp_over_Tparallel"],
        expected_t_perpendicular/expected_t_parallel, rtol=1e-12,
    )
    assert np.isclose(moments["mean_parallel_velocity_m_s"], expected_candidate_mean, rtol=1e-12, atol=1e-9)
    if result["distribution_kg_m_s_inverse3"] is None:
        assert result["population_relativistic_moments_identified"] is None
        assert result["population_relativistic_moment_status"] == "conditional_candidate_only_shape_not_identifiable"
    else:
        assert result["population_relativistic_moments_identified"] is not None
        assert result["population_relativistic_moment_status"] == "identified_from_fitted_distribution"


def test_relativistic_gyrotropic_cts_inverse_is_connected_to_dashboard_and_registries():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    dashboard = (root / "app.py").read_text(encoding="utf-8")
    assert "'full_em_gyrotropic_vdf_shape'" in dashboard
    assert "analyze_cts_spectrum_model(model='full_em_gyrotropic_vdf_shape'" in dashboard
    assert "population_relativistic_moments_identified" in dashboard

    advanced_dashboard = (
        root / "tis" / "ui" / "advanced_thomson_physics_page.py"
    ).read_text(encoding="utf-8")
    assert '"cts_full_em_gyrotropic_population_shape"' in advanced_dashboard
    assert "population_relativistic_moments_identified" in advanced_dashboard
    assert "Lorentz-transformed relativistic stress-energy tensor" in advanced_dashboard
    assert "tis.products.thomson.api.run_advanced_physics" in advanced_dashboard
    assert "midpoint-edge finite-volume" in advanced_dashboard
    assert "data_only_or_regularized_jacobian_rank" in advanced_dashboard

    formula = json.loads((root / "FORMULA_REGISTRY.json").read_text(encoding="utf-8"))
    packaged_formula = json.loads((root / "tis" / "data" / "FORMULA_REGISTRY.json").read_text(encoding="utf-8"))
    key = "cts_relativistic_gyrotropic_vdf_pressure_moments"
    assert formula == packaged_formula
    assert sum(item.get("execution_contract", {}).get("formula_key") == key for item in formula) == 1

    diagnostics = json.loads((root / "DIAGNOSTIC_REGISTRY.json").read_text(encoding="utf-8"))
    packaged_diagnostics = json.loads((root / "tis" / "data" / "DIAGNOSTIC_REGISTRY.json").read_text(encoding="utf-8"))
    assert diagnostics == packaged_diagnostics
    cts = next(item for item in diagnostics if item["diagnostic"] == "Collective Thomson / coherent scattering (CTS)")
    output_names = {item["name"] for item in cts["execution_contract"]["output_specs"]}
    assert {
        "population_relativistic_moments_candidate",
        "population_relativistic_moments_identified",
        "population_relativistic_moment_status",
    } <= output_names



def test_relativistic_gyrotropic_momentum_quadrature_normalizes_bigaussian_and_tabulated_vdfs():
    from tis.physics.shared.cts_relativistic import (
        ME as REL_ME,
        _momentum_grid,
    )

    bigaussian = {
        "kind": "relativistic_bigaussian",
        "temperature_perpendicular_eV": 2.0e4,
        "temperature_parallel_eV": 5.0e4,
    }
    _, _, f_bi, _, _, w_bi = _momentum_grid(bigaussian, REL_ME, 16)
    assert np.isclose(np.sum(w_bi * f_bi), 1.0, rtol=2e-12, atol=2e-12)
    assert np.all(w_bi > 0.0)

    p_perp = np.array([0.0, 0.7, 1.9, 4.2]) * 1.0e-21
    p_parallel = np.array([-3.0, -0.8, 1.1, 3.7]) * 1.0e-21
    raw = np.exp(
        -0.5 * (
            (p_perp[:, None] / 1.4e-21) ** 2
            + (p_parallel[None, :] / 1.8e-21) ** 2
        )
    )
    tabulated = {
        "kind": "tabulated_gyrotropic",
        "p_perpendicular_kg_m_s": p_perp,
        "p_parallel_kg_m_s": p_parallel,
        "distribution_kg_m_s_inverse3": raw,
    }
    pp, pa, f_tab, _, _, w_tab = _momentum_grid(tabulated, REL_ME, 8)

    def widths(axis):
        edges = np.empty(axis.size + 1)
        edges[1:-1] = 0.5 * (axis[:-1] + axis[1:])
        edges[0] = axis[0] - 0.5 * (axis[1] - axis[0])
        edges[-1] = axis[-1] + 0.5 * (axis[-1] - axis[-2])
        return np.diff(edges)

    expected_weights = (
        2.0 * np.pi * pp
        * widths(p_perp)[:, None]
        * widths(p_parallel)[None, :]
    )
    np.testing.assert_allclose(w_tab, expected_weights, rtol=2e-14, atol=0.0)
    assert np.isclose(np.sum(w_tab * f_tab), 1.0, rtol=2e-14, atol=2e-14)


def test_full_em_gyrotropic_registry_conditionals_match_the_declared_model_value():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    diagnostics = json.loads(
        (root / "DIAGNOSTIC_REGISTRY.json").read_text(encoding="utf-8")
    )
    cts = next(
        item for item in diagnostics
        if item["diagnostic"] == "Collective Thomson / coherent scattering (CTS)"
    )
    contract = cts["execution_contract"]
    model_spec = next(item for item in contract["input_specs"] if item["name"] == "model")
    declared_models = model_spec["unit"].split(";")[0].replace(" or ", ", ")
    model_values = {value.strip() for value in declared_models.split(",")}
    model_value = "full_em_gyrotropic_vdf_shape"
    assert model_value in model_values
    for item in contract["input_specs"]:
        required_when = item.get("required_when")
        if isinstance(required_when, dict):
            for selected_model in required_when.get("model", []):
                assert selected_model in model_values, (
                    f"{item['name']} requires undeclared model selector {selected_model}"
                )
        applies_when = item.get("applies_when_model")
        if isinstance(applies_when, str):
            for selected_model in applies_when.split(" or "):
                assert selected_model.strip() in model_values, (
                    f"{item['name']} applies to undeclared model selector {selected_model}"
                )
    for item in contract["output_specs"]:
        selected_model = item.get("available_when_model")
        if selected_model is not None:
            assert selected_model in model_values, (
                f"{item['name']} is available for undeclared model selector {selected_model}"
            )



def test_relativistic_gyrotropic_pressure_recovers_shifted_bimaxwellian_thermal_moments():
    from tis.physics.shared.cts_relativistic import (
        C as REL_C,
        E_CHARGE as REL_E_CHARGE,
        ME as REL_ME,
        _momentum_grid,
    )

    temperature_perpendicular_eV = 50.0
    temperature_parallel_eV = 80.0
    pth_perp = np.sqrt(2.0 * REL_ME * temperature_perpendicular_eV * REL_E_CHARGE)
    pth_parallel = np.sqrt(2.0 * REL_ME * temperature_parallel_eV * REL_E_CHARGE)
    p_perp = np.linspace(0.0, 6.0 * pth_perp, 121)
    parallel_drift = 2.5 * pth_parallel / REL_ME
    p_parallel = np.linspace(
        2.5 * pth_parallel - 7.0 * pth_parallel,
        2.5 * pth_parallel + 7.0 * pth_parallel,
        241,
    )
    raw = np.exp(
        -(p_perp[:, None] / pth_perp) ** 2
        -((p_parallel[None, :] - 2.5 * pth_parallel) / pth_parallel) ** 2
    )
    distribution = {
        "kind": "tabulated_gyrotropic",
        "p_perpendicular_kg_m_s": p_perp,
        "p_parallel_kg_m_s": p_parallel,
        "distribution_kg_m_s_inverse3": raw,
    }
    pp, pa, pdf, _, _, weights = _momentum_grid(distribution, REL_ME, 8)
    gamma = np.sqrt(1.0 + (pp**2 + pa**2) / (REL_ME * REL_C) ** 2)
    v_parallel = pa / (gamma * REL_ME)
    v_perpendicular = pp / (gamma * REL_ME)
    mean_v_parallel = float(np.sum(weights * pdf * v_parallel))
    beta_eckart = mean_v_parallel / REL_C
    gamma_eckart = 1.0 / np.sqrt(1.0 - beta_eckart**2)
    energy_density = float(np.sum(weights * pdf * gamma * REL_ME * REL_C**2))
    momentum_energy_flux = float(REL_C * np.sum(weights * pdf * pa))
    parallel_stress = float(np.sum(weights * pdf * pa * v_parallel))
    particle_frame_density_ratio = np.sqrt(1.0 - beta_eckart**2)
    t_parallel = gamma_eckart**2 * (
        parallel_stress - 2.0 * beta_eckart * momentum_energy_flux
        + beta_eckart**2 * energy_density
    ) / (particle_frame_density_ratio * REL_E_CHARGE)
    uncentered_t_parallel = parallel_stress / REL_E_CHARGE
    t_perpendicular = float(
        0.5 * np.sum(weights * pdf * pp * v_perpendicular)
        / (particle_frame_density_ratio * REL_E_CHARGE)
    )
    assert np.isclose(mean_v_parallel, parallel_drift, rtol=0.01)
    assert np.isclose(t_parallel, temperature_parallel_eV, rtol=0.01)
    assert np.isclose(t_perpendicular, temperature_perpendicular_eV, rtol=0.01)
    assert uncentered_t_parallel > 5.0 * t_parallel
