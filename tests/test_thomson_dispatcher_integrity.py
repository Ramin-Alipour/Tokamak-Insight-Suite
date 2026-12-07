"""Cross-check advanced Analysis-1 Dashboard choices against executable API routes."""

import pytest

from tis.ui.advanced_thomson_physics_page import MODEL_LABELS
from tokamak_analysis.cts_full_physics import (
    ADVANCED_THOMSON_PHYSICS_MODELS,
    run_advanced_thomson_physics,
)


def test_every_advanced_dashboard_choice_has_a_public_dispatch_route():
    assert set(MODEL_LABELS) <= ADVANCED_THOMSON_PHYSICS_MODELS


def test_dispatcher_error_lists_every_supported_route():
    with pytest.raises(ValueError) as exc_info:
        run_advanced_thomson_physics("not_a_real_analysis1_model")
    message = str(exc_info.value)
    for model in sorted(ADVANCED_THOMSON_PHYSICS_MODELS):
        assert model in message
    assert "no automatic model substitution" in message


def test_supported_route_set_contains_spatial_and_full_em_inverses():
    assert {
        "thomson_joint_spatial_spectra",
        "thomson_psf_profile_inverse",
        "landau_fdt_full_em_constitutive",
        "cts_tabulated_evdf_landau",
        "cts_electrostatic_measured_spectrum_inference",
    } <= ADVANCED_THOMSON_PHYSICS_MODELS


def test_dashboard_only_models_dispatch_to_their_physical_solvers(monkeypatch):
    """Every newly exposed Analysis-1 choice must execute a real solver route."""
    import importlib

    from tis.products.thomson.physics import cts_full_physics as physics

    inference = importlib.import_module("tis.physics.shared.thomson_inference")
    poisson_evdf = importlib.import_module("tis.physics.shared.thomson_evdf_poisson")

    def marker(name):
        return lambda *args, **kwargs: {"solver": name, "args": args, "kwargs": kwargs}

    monkeypatch.setattr(physics, "analyze_landau_fdt_full_em_spectrum",
                        marker("landau_fdt_full_em_spectrum"))
    monkeypatch.setattr(physics, "collective_multi_population_tabulated_electron_spectral_density",
                        marker("cts_multi_population_tabulated_evdf_landau"))
    monkeypatch.setattr(inference, "fit_optical_thomson_poisson_counts",
                        marker("thomson_poisson_count_fit"))
    monkeypatch.setattr(poisson_evdf, "reconstruct_thomson_evdf_poisson",
                        marker("thomson_projected_evdf_poisson"))
    monkeypatch.setattr(physics, "infer_thomson_path_averaged_density",
                        marker("thomson_channel_path_averaged_density"))

    monkeypatch.setattr(
        importlib.import_module("tis.physics.shared.cts_full_em"),
        "fit_full_em_gyrotropic_population_shape",
        marker("cts_full_em_gyrotropic_population_shape"),
    )

    routes = {
        "landau_fdt_full_em_spectrum": "landau_fdt_full_em_spectrum",
        "cts_multi_population_tabulated_evdf_landau": "cts_multi_population_tabulated_evdf_landau",
        "thomson_poisson_count_fit": "thomson_poisson_count_fit",
        "thomson_projected_evdf_poisson": "thomson_projected_evdf_poisson",
        "thomson_channel_path_averaged_density": "thomson_channel_path_averaged_density",
        "cts_full_em_gyrotropic_population_shape": "cts_full_em_gyrotropic_population_shape",
    }
    for model, expected in routes.items():
        result = physics.run_advanced_thomson_physics(model, marker=17)
        assert result["solver"] == expected
        assert result["args"] == ()
        assert result["kwargs"] == {"marker": 17}
        assert result["public_physics_entrypoint"] == model
        assert result["automatic_model_substitution"] is False



def test_full_em_fast_ion_shape_is_exposed_through_product_api_and_dashboard(monkeypatch):
    from tis.products.thomson import api
    from tis.products.thomson.physics import cts_full_physics
    from tis.ui.advanced_thomson_physics_page import EXAMPLES, MODEL_LABELS

    captured = {}

    def dispatcher(model, *args, **kwargs):
        captured["model"] = model
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"solver": "full_em_gyrotropic_population_shape"}

    monkeypatch.setattr(cts_full_physics, "run_advanced_thomson_physics", dispatcher)
    result = api.fit_full_em_gyrotropic_population_shape(
        [0.0, 1.0], [1.0, 1.1], population_kind="fast_ion"
    )
    assert result["solver"] == "full_em_gyrotropic_population_shape"
    assert captured["model"] == "cts_full_em_gyrotropic_population_shape"
    assert captured["args"] == ([0.0, 1.0], [1.0, 1.1])
    assert captured["kwargs"] == {"population_kind": "fast_ion"}
    assert "cts_full_em_gyrotropic_population_shape" in MODEL_LABELS
    assert "cts_full_em_gyrotropic_population_shape" in EXAMPLES
    assert EXAMPLES["cts_full_em_gyrotropic_population_shape"]["population_kind"] == "fast_ion"



def test_analysis1_subanalysis_routes_are_closed_across_registry_api_and_dashboard():
    import json
    from pathlib import Path

    from tis.products.thomson import api
    from tis.ui.advanced_thomson_physics_page import MODEL_LABELS
    from tokamak_analysis.cts_full_physics import ADVANCED_THOMSON_PHYSICS_MODELS

    registry_path = Path(__file__).resolve().parents[1] / "DIAGNOSTIC_REGISTRY.json"
    rows = json.loads(registry_path.read_text(encoding="utf-8"))
    by_name = {row["diagnostic"]: row for row in rows}
    required_contracts = {
        "Thomson scattering",
        "Collective Thomson / coherent scattering (CTS)",
        "Thomson spatial profile reconstruction",
        "Thomson spectral distribution",
        "General relativistic 3-D optical Thomson EVDF reconstruction",
        "Optical Thomson physical multi-view 3-D EVDF reconstruction",
    }
    assert required_contracts <= set(by_name)
    for name in required_contracts:
        contract = by_name[name]["execution_contract"]
        assert contract.get("algorithm"), name
        assert contract.get("function_links"), name
        assert contract.get("test_links"), name

    assert callable(api.analyze_spectra)
    assert callable(api.analyze_spectral_distribution)
    assert callable(api.fit_gyrotropic)
    assert callable(api.fit_temperature_tensor)
    assert callable(api.reconstruct_joint_spatial_spectra)
    assert callable(api.fit_full_em_gyrotropic_population_shape)
    required_dashboard_models = {
        "thomson_poisson_count_fit",
        "thomson_joint_spatial_spectra",
        "gyrotropic_bi_kappa_spectral_fit",
        "thomson_full_temperature_tensor_spectral_fit",
        "cts_electrostatic_measured_spectrum_inference",
        "cts_full_em_spatial_profiles",
        "cts_full_em_gyrotropic_population_shape",
    }
    assert required_dashboard_models <= set(MODEL_LABELS)
    assert required_dashboard_models <= ADVANCED_THOMSON_PHYSICS_MODELS
