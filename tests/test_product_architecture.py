from __future__ import annotations

import pytest

from tis.products.catalog import (
    get_product,
    list_products,
    list_product_analyses,
    product_for_analysis,
    validate_product_catalog,
)
from tis.products.api import execute_product_analysis


def test_product_catalog_reconciles_all_families_and_registered_workflows():
    status = validate_product_catalog()
    assert status == {
        "product_count": 20,
        "product_ids_ordered": True,
        "analysis_entry_point_count": sum(len(item["entry_ids"]) for item in list_products()),
        "analysis_ids_unique": True,
        "every_analysis_has_one_product_owner": True,
        "product_slugs_unique": True,
        "product_api_modules_unique": True,
        "instrumentation_support_is_cross_cutting": True,
    }
    assert len(list_products()) == 20


def test_product_lookup_accepts_stable_slug_and_returns_defensive_copy():
    by_id = get_product(1)
    by_slug = get_product("thomson-scattering")
    assert by_id["id"] == by_slug["id"] == 1
    assert by_id["entry_ids"] == [1, 30, 46, 81, 82, 83, 84, 85, 86, 87, 88, 89]
    by_id["entry_ids"].clear()
    assert len(get_product(1)["entry_ids"]) == 12


def test_every_registered_analysis_has_exactly_one_product_owner():
    for product in list_products():
        for entry_id in product["entry_ids"]:
            assert product_for_analysis(entry_id)["id"] == product["id"]


def test_product_analysis_listing_uses_canonical_registry_contracts():
    entries = list_product_analyses(1)
    assert [entry["id"] for entry in entries] == get_product(1)["entry_ids"]
    assert entries[0]["module"] == "thomson_workflow"
    assert entries[0]["function"] == "analyze_thomson_spectra"

def test_thomson_dashboard_contract_and_runtime_resolver_share_one_callable_map():
    from tis.products.catalog import THOMSON_ENTRY_POINTS
    from tis.products.thomson.registry import THOMSON_ENTRY_POINTS as runtime_entry_points

    entries = list_product_analyses("thomson-scattering")
    assert runtime_entry_points is THOMSON_ENTRY_POINTS
    assert {entry["id"] for entry in entries} == set(THOMSON_ENTRY_POINTS)
    for entry in entries:
        assert (entry["module"], entry["function"]) == THOMSON_ENTRY_POINTS[entry["id"]]


def test_execution_api_forwards_arguments_without_changing_measurements(monkeypatch):
    import tis.products.api as api

    captured = {}
    sentinel = object()

    def solver(wavelength_nm, spectra, *, calibration_tag):
        captured["wavelength_nm"] = wavelength_nm
        captured["spectra"] = spectra
        captured["calibration_tag"] = calibration_tag
        return sentinel

    from types import SimpleNamespace

    monkeypatch.setattr(
        api, "get_product",
        lambda product_id: {
            "product_id": product_id,
            "entry_ids": [1],
            "entry_points": [{
                "id": 1,
                "module": "test_thomson_solver",
                "function": "solver",
            }],
        },
    )
    monkeypatch.setattr(
        api, "import_module",
        lambda module_path: SimpleNamespace(solver=solver),
    )
    wavelength = [526.0, 527.0, 528.0]
    spectra = [[1.0, 2.0, 1.0]]
    result = execute_product_analysis(
        "thomson-scattering", 1, wavelength, spectra,
        calibration_tag="operator-calibrated",
    )
    assert result is sentinel
    assert captured == {
        "wavelength_nm": wavelength,
        "spectra": spectra,
        "calibration_tag": "operator-calibrated",
    }


def test_execution_api_rejects_cross_product_analysis_ids_before_solver(monkeypatch):
    import tis.products.api as api

    with pytest.raises(ValueError, match="not owned by product"):
        execute_product_analysis("thomson-scattering", 2)


def test_thomson_registered_solver_modules_import_through_product_boundary():
    from importlib import import_module

    product = get_product("thomson-scattering")
    for entry in product["entry_points"]:
        module_path = (
            product["api_module"] + ".physics." + entry["module"]
        )
        module = import_module(module_path)
        assert callable(getattr(module, entry["function"]))


def test_product_lookup_rejects_unknown_and_boolean_identifiers():
    with pytest.raises(ValueError, match="product_id"):
        get_product(True)
    with pytest.raises(KeyError, match="Unknown specialist product"):
        get_product("not-a-product")

def test_dependency_inventory_separates_solver_closures_from_shared_platform_imports():
    from tis.products.dependencies import build_dependency_inventory

    inventory = build_dependency_inventory()
    assert inventory["product_count"] == 20
    products = {row["product_id"]: row for row in inventory["products"]}
    thomson = products["thomson-scattering"]
    langmuir = products["langmuir-electrostatic-probes"]
    assert "tis.products.thomson.physics.thomson_workflow" in thomson["entry_point_modules"]
    assert "tis.physics.shared.thomson_inference" in thomson["transitive_domain_modules"]
    assert "tokamak_analysis.langmuir_probe" in langmuir["entry_point_modules"]
    assert "tokamak_analysis.langmuir_probe" in langmuir["product_local_domain_modules"]
    assert set(inventory["shared_domain_modules"]) <= {
        module for row in products.values()
        for module in row["transitive_domain_modules"]
    }
    assert all(module.startswith(("tokamak_analysis.", "tis.products.", "tis.physics.shared.")) for module in inventory["shared_domain_modules"])



def test_all_twenty_products_have_importable_public_package_boundaries():
    from tis.products import load_product_api

    for product in list_products():
        api = load_product_api(product["product_id"])
        assert api.PRODUCT_ID == product["product_id"]
        assert callable(getattr(api, "run_analysis", None))
        assert product["api_module"].startswith("tis.products.")
        for entry in product["entry_points"]:
            if product["id"] >= 3:
                assert callable(getattr(api, entry["function"]))


def test_product_packages_do_not_import_another_products_private_modules():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "tis" / "products"
    for path in root.glob("*/**/*.py"):
        if path.parent == root:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not (
                    name.startswith("tis.products.")
                    and name.split(".")[2] not in {"api", "catalog", "dependencies"}
                    and name.split(".")[2] != path.parent.name
                ), f"{path} imports another product's private module: {name}"



def test_named_product_workflow_wrappers_dispatch_to_their_own_registered_ids(monkeypatch):
    from importlib import import_module
    from tis.products import load_product_api

    for product in list_products():
        api = load_product_api(product["product_id"])
        api_impl = import_module(product["api_module"] + ".api")
        monkeypatch.setattr(
            api_impl,
            "execute_product_analysis",
            lambda product_id, analysis_id, *args, **kwargs: (
                product_id, analysis_id, args, kwargs
            ),
        )
        if product["id"] == 1:
            calls = [
                ("analyze_spectra", 1),
                ("analyze_cts", 30),
                ("reconstruct_profiles", 46),
                ("analyze_spectral_distribution", 81),
                ("fit_gyrotropic", 82),
                ("fit_temperature_tensor", 83),
                ("analyze_landau_fdt_convergence", 84),
                ("reconstruct_relativistic_evdf", 85),
                ("compare_temperature_tensor_models", 86),
                ("infer_path_averaged_density", 87),
                ("reconstruct_nonrelativistic_3d_evdf", 88),
                ("reconstruct_thomson_evdf_poisson", 89),
            ]
        elif product["id"] == 2:
            calls = [
                ("analyze_langmuir_iv", 2),
                ("analyze_probe_iv_compatibility", 16),
                ("analyze_ball_pen", 17),
                ("analyze_gundestrup", 18),
                ("analyze_multipin", 19),
                ("analyze_potential_arrays", 20),
            ]
        else:
            calls = [(entry["function"], entry["id"]) for entry in product["entry_points"]]
        for function_name, expected_id in calls:
            function = getattr(api, function_name)
            if product["id"] == 2 and function_name in {"analyze_langmuir_iv", "analyze_probe_iv_compatibility"}:
                result = function("voltage", "current")
            elif product["id"] == 2 and function_name in {"analyze_ball_pen"}:
                result = function([0.0], [1.0])
            elif product["id"] == 2 and function_name == "analyze_gundestrup":
                result = function([0.0, 1.0, 2.0], [1.0, 2.0, 1.0])
            elif product["id"] == 2 and function_name == "analyze_multipin":
                result = function([0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]], [0.0, 1.0])
            elif product["id"] == 2 and function_name == "analyze_potential_arrays":
                result = function([2.0], [1.0])
            else:
                result = function("sentinel")
            assert result[0] == product["product_id"]
            assert result[1] == expected_id



def test_thomson_shared_physics_dependencies_import_from_canonical_shared_package():
    """Shared kernels must not depend on the product package's __path__ fallback."""
    from importlib import import_module

    shared_modules = (
        "formula_library",
        "thomson_identifiability",
        "cts_full_em",
        "cts_landau_fdt",
        "cts_fdt",
        "cts_landau_em",
        "cts_full_wave",
        "cts_em_background",
        "cts_kappa",
        "cts_kappa_dispersion",
        "thomson_generalized_dispersion",
        "cts_collisions",
        "cts_bgk_fdt",
        "cts_stokes_transfer",
        "cts_magnetoionic",
        "cts_spatial_inference",
        "cts_initialization",
        "thomson_kinetic_models",
        "ece_kinetic",
        "ece_kinetic_modes",
        "thomson_evdf",
        "thomson_joint_spatial_spectral",
        "thomson_anisotropic_inference",
        "thomson_gap_closure",
        "thomson_kinetic_background",
        "thomson_n_population",
        "cts_geometry_uncertainty",
        "thomson_generalized_dispersion",
        "thomson_inference",
        "thomson_inference_closure",
        "thomson_spatial_mixing",
    )
    for module_name in shared_modules:
        module = import_module(f"tis.physics.shared.{module_name}")
        assert module.__name__ == f"tis.physics.shared.{module_name}"

    from tis.products.thomson.api import (
        analyze_spectra,
        analyze_cts,
        analyze_spectral_distribution,
        analyze_landau_fdt_convergence,
    )
    assert all(callable(function) for function in (
        analyze_spectra,
        analyze_cts,
        analyze_spectral_distribution,
        analyze_landau_fdt_convergence,
    ))



def test_product_solver_resolution_uses_the_owned_specialist_package(monkeypatch):
    import tis.products.api as api
    from types import SimpleNamespace

    sentinel_solver = lambda wavelength_nm: wavelength_nm
    monkeypatch.setattr(
        api,
        "get_product",
        lambda product_id: {
            "product_id": product_id,
            "entry_ids": [1],
            "entry_points": [{
                "id": 1,
                "module": "thomson_workflow",
                "function": "analyze_thomson_spectra",
            }],
        },
    )
    captured = {}

    def fake_import(module_path):
        captured["module_path"] = module_path
        return SimpleNamespace(analyze_thomson_spectra=sentinel_solver)

    monkeypatch.setattr(api, "import_module", fake_import)
    assert api.resolve_product_analysis("thomson-scattering", 1) is sentinel_solver
    assert captured["module_path"] == (
        "tis.products.thomson.physics.thomson_workflow"
    )


def test_product_solver_resolution_rejects_cross_product_analysis():
    import tis.products.api as api

    with pytest.raises(ValueError, match="not owned by product"):
        api.resolve_product_analysis("thomson-scattering", 2)

def test_thomson_product_import_namespace_is_isolated_from_shared_physics():
    """Shared kernels resolve explicitly; the product package has no path fallback."""
    from pathlib import Path
    import tis.products.thomson.physics as product_physics
    from tis.products.thomson.physics import advanced_inference
    from tis.physics.shared import formula_library

    product_root = Path(product_physics.__file__).resolve().parent
    package_paths = tuple(Path(item).resolve() for item in product_physics.__path__)
    assert package_paths == (product_root,)
    assert advanced_inference.__name__ == (
        "tis.products.thomson.physics.advanced_inference"
    )
    assert formula_library.__name__ == "tis.physics.shared.formula_library"

def test_advanced_thomson_dashboard_workflows_use_public_product_api(monkeypatch):
    from tis.products.thomson import api
    from tis.physics.shared import (
        thomson_population_mixture,
        thomson_n_population,
        thomson_kinetic_background,
        cts_geometry_uncertainty,
    )

    cases = (
        (
            thomson_population_mixture,
            "fit_two_population_relativistic_thomson_spectrum",
            api.fit_two_population_relativistic_spectrum,
        ),
        (
            thomson_n_population,
            "fit_n_population_relativistic_thomson_spectrum",
            api.fit_n_population_relativistic_spectrum,
        ),
        (
            thomson_kinetic_background,
            "fit_noncollective_kinetic_thomson_with_background",
            api.fit_kinetic_spectrum_with_background,
        ),
        (
            cts_geometry_uncertainty,
            "propagate_full_em_cts_ray_geometry_uncertainty",
            api.propagate_full_em_cts_ray_geometry_uncertainty,
        ),
    )
    for module, function_name, public_function in cases:
        sentinel = object()
        captured = {}

        def fake_solver(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return sentinel

        monkeypatch.setattr(module, function_name, fake_solver)
        result = public_function("measured-input", calibration="explicit")
        assert result is sentinel
        assert captured == {
            "args": ("measured-input",),
            "kwargs": {"calibration": "explicit"},
        }


def test_every_thomson_analysis_resolves_through_product_owned_registry():
    from tis.products.thomson.registry import THOMSON_ENTRY_POINTS, THOMSON_ANALYSIS_IDS
    from tis.products.api import resolve_product_analysis

    expected_ids = {1, 30, 46, 81, 82, 83, 84, 85, 86, 87, 88, 89}
    assert THOMSON_ANALYSIS_IDS == expected_ids
    assert set(get_product("thomson-scattering")["entry_ids"]) == expected_ids

    for analysis_id in sorted(expected_ids):
        solver = resolve_product_analysis("thomson-scattering", analysis_id)
        module_name, function_name = THOMSON_ENTRY_POINTS[analysis_id]
        assert callable(solver)
        assert solver.__module__ == (
            f"tis.products.thomson.physics.{module_name}"
        )
        assert solver.__name__ == function_name


def test_thomson_public_api_exports_all_dashboard_capabilities():
    from tis.products.thomson import api

    assert "run_analysis" in api.__all__
    assert api.PRODUCT_ID == "thomson-scattering"
    for name in api.__all__:
        if name == "PRODUCT_ID":
            continue
        assert callable(getattr(api, name))



def test_analysis_one_reports_product_owned_canonical_entry_point(monkeypatch):
    from importlib import import_module
    from tis.products.thomson.physics import thomson_workflow

    shared_inference = import_module("tis.physics.shared.thomson_inference")
    monkeypatch.setattr(
        shared_inference,
        "analyze_thomson_spectra",
        lambda *args, **kwargs: {"solver": "shared-kernel"},
    )
    shared_result = thomson_workflow.analyze_thomson_spectra(
        [526.0, 527.0, 528.0], [[1.0, 2.0, 1.0]]
    )
    expected_entry_point = (
        "tis.products.thomson.physics.thomson_workflow.analyze_thomson_spectra"
    )
    assert shared_result["analysis_id"] == 1
    assert shared_result["canonical_entry_point"] == expected_entry_point

    full_physics = import_module("tis.products.thomson.physics.cts_full_physics")
    monkeypatch.setattr(
        full_physics,
        "run_advanced_thomson_physics",
        lambda *args, **kwargs: {"solver": "advanced-kernel"},
    )
    advanced_result = thomson_workflow.analyze_thomson_spectra(
        [526.0, 527.0, 528.0],
        [[1.0, 2.0, 1.0], [1.5, 2.5, 1.5]],
        model="gyrotropic_bi_maxwellian",
    )
    assert advanced_result["analysis_id"] == 1
    assert advanced_result["canonical_entry_point"] == expected_entry_point

def test_thomson_product_solver_modules_do_not_shadow_top_level_definitions():
    """Prevent later wrappers from silently replacing an earlier solver implementation."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "tis" / "products" / "thomson" / "physics"
    modules = (
        "thomson_workflow.py",
        "thomson_distribution.py",
        "cts_analysis.py",
        "cts_full_physics.py",
    )
    for filename in modules:
        source = (root / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        names = [
            node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        assert not duplicates, (
            f"{filename} contains shadowed top-level solver definitions: {duplicates}"
        )




def test_advanced_thomson_dashboard_api_routes_through_product_boundary(monkeypatch):
    from tis.products.thomson import api
    from tis.products.thomson.physics import cts_full_physics

    sentinel = {"solver": "advanced-kernel", "model": "cts_tabulated_evdf_landau"}
    captured = {}

    def fake_dispatch(model, *args, **kwargs):
        captured["model"] = model
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(cts_full_physics, "run_advanced_thomson_physics", fake_dispatch)
    result = api.run_advanced_physics(
        "cts_tabulated_evdf_landau",
        [1.0, 2.0, 3.0],
        velocity_grid_m_s=[-2.0, 0.0, 2.0],
        probability_density_s_per_m=[0.1, 0.8, 0.1],
    )

    assert result is sentinel
    assert captured == {
        "model": "cts_tabulated_evdf_landau",
        "args": ([1.0, 2.0, 3.0],),
        "kwargs": {
            "velocity_grid_m_s": [-2.0, 0.0, 2.0],
            "probability_density_s_per_m": [0.1, 0.8, 0.1],
        },
    }
    assert "run_advanced_physics" in api.__all__



def test_advanced_thomson_dashboard_does_not_bypass_product_api():
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "tis" / "ui" / "advanced_thomson_physics_page.py"
    ).read_text(encoding="utf-8")

    assert "from tis.products.thomson.api import (" in source
    assert "run_advanced_physics," in source
    assert "fit_cts_ion_species_flows," in source
    assert "fit_full_em_cts_spatial_profiles," in source
    assert 'result = fit_cts_ion_species_flows(**config)' in source
    assert 'result = fit_full_em_cts_spatial_profiles(**config)' in source
    assert "from tis.products.thomson.physics.cts_full_physics import run_advanced_thomson_physics" not in source
    assert "run_advanced_thomson_physics(" not in source


def test_cts_species_flow_and_full_em_spatial_solvers_use_public_product_api(monkeypatch):
    from tis.products.thomson import api

    calls = []

    def fake_advanced(model, *args, **kwargs):
        calls.append((model, args, kwargs))
        return {"selected_model": model, "measured_input": args[0]}

    monkeypatch.setattr(api, "run_advanced_physics", fake_advanced)

    species_result = api.fit_cts_ion_species_flows(
        "measured-cts-spectrum",
        ion_species=["D+", "He2+"],
        ion_fractions=[0.8, 0.2],
        electron_density_m3=2.0e19,
    )
    spatial_result = api.fit_full_em_cts_spatial_profiles(
        "measured-full-em-spectrum",
        frequency_resolved_geometry="supplied-ray-volume",
    )

    assert species_result == {
        "selected_model": "cts_multi_ion_flow_inference",
        "measured_input": "measured-cts-spectrum",
    }
    assert spatial_result == {
        "selected_model": "cts_full_em_spatial_profiles",
        "measured_input": "measured-full-em-spectrum",
    }
    assert calls == [
        (
            "cts_multi_ion_flow_inference",
            ("measured-cts-spectrum",),
            {"ion_species": ["D+", "He2+"], "ion_fractions": [0.8, 0.2],
             "electron_density_m3": 2.0e19},
        ),
        (
            "cts_full_em_spatial_profiles",
            ("measured-full-em-spectrum",),
            {"frequency_resolved_geometry": "supplied-ray-volume"},
        ),
    ]
    assert "fit_cts_ion_species_flows" in api.__all__
    assert "fit_full_em_cts_spatial_profiles" in api.__all__


def test_tabulated_evdf_cts_forward_models_are_exposed_by_product_api(monkeypatch):
    from tis.products.thomson import api

    calls = []
    monkeypatch.setattr(
        api, "run_advanced_physics",
        lambda model, *args, **kwargs: calls.append((model, args, kwargs)) or model,
    )
    measured = [1.0, 2.0, 3.0]
    grid = [-3.0, -1.0, 1.0, 3.0]
    pdf = [0.0, 0.25, 0.25, 0.0]
    assert api.calculate_cts_tabulated_evdf_spectrum(
        measured, electron_velocity_grid_m_s=grid,
        electron_probability_density_s_m=pdf, ion_species=["D+"],
    ) == "cts_tabulated_evdf_landau"
    assert api.calculate_cts_multi_population_tabulated_evdf_spectrum(
        measured, population_velocity_grids_m_s=[grid],
        population_probability_densities_s_m=[pdf],
    ) == "cts_multi_population_tabulated_evdf_landau"
    assert calls[0][1] == (measured,)
    assert calls[0][2]["electron_velocity_grid_m_s"] == grid
    assert calls[1][1] == (measured,)
    assert "calculate_cts_tabulated_evdf_spectrum" in api.__all__
    assert "calculate_cts_multi_population_tabulated_evdf_spectrum" in api.__all__

def test_thomson_package_root_reexports_complete_public_api():
    """The package loaded by the product catalog must expose every public API callable."""
    from tis.products import load_product_api
    from tis.products.thomson import api as implementation_api

    package_api = load_product_api("thomson-scattering")
    assert package_api.__all__ == implementation_api.__all__
    for name in implementation_api.__all__:
        assert getattr(package_api, name) is getattr(implementation_api, name)

def test_main_optical_thomson_dashboard_uses_the_product_execution_api():
    """The primary Analysis-1 UI must not bypass the registered product API."""
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    start = source.index("if mode=='Thomson multi-channel spectral inference':")
    end = source.index("\n    elif mode=='ECE channel/profile analysis':", start)
    workflow = source[start:end]
    normalized_workflow = "".join(workflow.split())

    assert "analysis_id=1" in normalized_workflow
    assert "result=product_api.run_analysis(analysis_id,wavelengths,spectra,radii,**kwargs)" in normalized_workflow
    assert "channel_result=product_api.run_analysis" not in normalized_workflow
    assert "reconstruct_thomson_profile_from_spectra(wavelengths,spectra,radii,**kwargs)" not in workflow
    assert "analyze_thomson_spectra(wavelengths,spectra,radii,**kwargs)" not in workflow

def test_all_thomson_registered_entry_points_import_through_product_resolver():
    from tis.products.api import resolve_product_analysis
    from tis.products.thomson.registry import THOMSON_ENTRY_POINTS

    assert set(THOMSON_ENTRY_POINTS) == set(get_product("thomson-scattering")["entry_ids"])
    for analysis_id in sorted(THOMSON_ENTRY_POINTS):
        solver = resolve_product_analysis("thomson-scattering", analysis_id)
        assert callable(solver), f"Thomson analysis {analysis_id} did not resolve to a callable"
        assert solver.__module__.startswith("tis.products.thomson.physics."), (
            analysis_id, solver.__module__
        )
