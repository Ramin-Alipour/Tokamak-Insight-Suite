"""Product-oriented dashboard view over the canonical analysis registry."""
from __future__ import annotations

import json
from typing import Any

from tis.products import (
    get_product,
    list_products,
    build_dependency_inventory,
    load_product_api,
)


def render_product_workspace_page(st: Any) -> None:
    """Render product ownership, contracts, and a real registered execution path."""
    products = list_products()
    st.title("Specialist Product Workspace")
    st.caption(
        "Twenty specialist products share the TIS platform. Each workflow is "
        "resolved through its owning product API and canonical executable registry."
    )
    selected_id = st.selectbox(
        "Specialist product",
        options=[item["id"] for item in products],
        format_func=lambda product_id: (
            f"{product_id:02d} · "
            + next(item["name"] for item in products if item["id"] == product_id)
        ),
        key="tis_specialist_product",
    )
    product = get_product(selected_id)
    st.subheader(product["name"])
    st.caption(
        f"Product ID: {product['product_id']} · "
        f"Family: {product.get('category', 'physical_diagnostic')} · "
        f"{product['execution_entry_point_count']} registered workflows"
    )
    st.write(product.get("description", ""))
    product_api = load_product_api(product["product_id"])
    st.markdown("**Public Python API**")
    st.code(product["api_module"], language="python")
    st.caption(
        "Exported capabilities: "
        + ", ".join(getattr(product_api, "__all__", ()))
    )
    if product["id"] == 20:
        st.info(
            "This is a cross-cutting instrumentation-support product. Its "
            "calibration and measurement services are shared dependencies, not "
            "a substitute for diagnostic-specific physical inference."
        )

    rows = []
    for entry in product["entry_points"]:
        contract = entry.get("execution_contract") or {}
        rows.append({
            "ID": entry["id"],
            "Workflow": entry["name"],
            "Callable": (
                f"{product['api_module']}.physics."
                f"{entry['module']}.{entry['function']}"
            ),
            "Execution level": contract.get("execution_level", "reference_only"),
            "Completeness": contract.get("completeness", "incomplete"),
        })
    st.dataframe(rows, width="stretch", hide_index=True)

    inventory = build_dependency_inventory()
    dependency_row = next(
        item for item in inventory["products"]
        if item["product_id"] == product["product_id"]
    )
    with st.expander("Code ownership and dependency boundary"):
        st.write({
            "registered_solver_modules": dependency_row["entry_point_modules"],
            "product_local_domain_modules": dependency_row["product_local_domain_modules"],
            "shared_domain_modules": dependency_row["shared_domain_modules"],
            "shared_platform_dependencies": dependency_row["shared_platform_dependencies"],
        })
        st.caption(
            "Static AST import closure. Dynamic imports, runtime plugins, "
            "non-Python resources and third-party package constraints are not included."
        )

    st.markdown("### Selected workflow contract")
    selected_analysis_id = st.selectbox(
        "Workflow",
        options=product["entry_ids"],
        format_func=lambda analysis_id: (
            f"{analysis_id} · "
            + next(item["name"] for item in product["entry_points"]
                   if item["id"] == analysis_id)
        ),
        key=f"tis_product_workflow_{selected_id}",
    )
    entry = next(
        item for item in product["entry_points"]
        if item["id"] == selected_analysis_id
    )
    contract = entry.get("execution_contract") or {}
    st.caption(
        f"Callable: {product['api_module']}.physics."
        f"{entry['module']}.{entry['function']}"
    )
    st.markdown(contract.get("algorithm", "No algorithm description declared."))
    left, right = st.columns(2)
    with left:
        st.markdown("**Inputs**")
        st.json(contract.get("input_specs", []))
    with right:
        st.markdown("**Outputs**")
        st.json(contract.get("output_specs", []))
    if contract.get("limitations"):
        with st.expander("Scientific limitations and assumptions"):
            st.write({
                "assumptions": contract.get("assumptions", []),
                "limitations": contract.get("limitations", []),
            })

    st.markdown("### Execute selected workflow")
    st.caption(
        "Provide measured/calibrated inputs as a JSON object. The Dashboard "
        "passes these values unchanged to the registered product solver; it "
        "does not invent calibration, geometry, uncertainty, or plasma parameters."
    )
    if selected_id == 1 and selected_analysis_id == 1:
        st.caption(
            "Analysis 1 also accepts likelihood='independent_Poisson' for one calibrated "
            "integer-count spectrum: provide wavelength_nm, observed_counts, laser_wavelength_nm, "
            "scattering_angle_rad and the measured instrument_response. Select model='non_collective_kappa' "
            "or 'non_collective_maxwellian'; the Kappa branch requires kappa>3/2."
        )
    required_inputs = [
        spec["name"] for spec in contract.get("input_specs", [])
        if spec.get("required", False)
    ]
    if required_inputs:
        st.write({"unconditionally_required_inputs": required_inputs})
    payload_text = st.text_area(
        "Solver input payload (JSON object)",
        value="{}",
        height=240,
        key=f"tis_product_payload_{selected_id}_{selected_analysis_id}",
    )
    if st.button(
        "Execute registered workflow",
        type="primary",
        key=f"tis_product_execute_{selected_id}_{selected_analysis_id}",
    ):
        try:
            payload = json.loads(payload_text)
            if not isinstance(payload, dict):
                raise ValueError("The input payload must be a JSON object keyed by declared input name.")
            result = product_api.run_analysis(selected_analysis_id, **payload)
            st.success(
                f"Workflow {selected_analysis_id} completed through "
                f"{product['product_id']} public API."
            )
            if selected_id == 1 and selected_analysis_id == 1 and result.get("likelihood") == "independent_Poisson":
                st.markdown("### Optical Thomson Poisson count-space inference")
                st.json({
                    "model": result.get("model"),
                    "distribution_model": result.get("distribution_model"),
                    "Te_eV": result.get("electron_temperature_eV"),
                    "Te_1sigma_eV": result.get("electron_temperature_uncertainty_eV"),
                    "q_parallel_flow_m_s": result.get("electron_velocity_projection_m_s"),
                    "q_parallel_flow_1sigma_m_s": result.get("electron_velocity_projection_uncertainty_m_s"),
                    "kappa": result.get("kappa"),
                    "kappa_1sigma": result.get("kappa_uncertainty"),
                    "Poisson_deviance": result.get("poisson_deviance"),
                    "reduced_Poisson_deviance": result.get("reduced_poisson_deviance"),
                    "identifiability": result.get("identifiability"),
                    "absolute_density_inference": result.get("density_inference_available"),
                })
            if selected_id == 1 and selected_analysis_id == 1:
                st.markdown("### Optical Thomson physical inference")
                st.json({
                    "selected_model": result.get("model"),
                    "model_validity": result.get("model_validity"),
                    "parameter_identifiability": result.get("parameter_identifiability"),
                    "result_classification": result.get("result_classification"),
                })
                channel_rows = []
                for index, channel in enumerate(result.get("channels", [])):
                    evdf = channel.get("electron_velocity_distribution") or {}
                    closure = evdf.get("projected_moment_thermodynamic_closure") or {}
                    channel_rows.append({
                        "Channel": index,
                        "Radius (m)": channel.get("radius_m"),
                        "Te (eV)": channel.get("electron_temperature_eV"),
                        "Flow projection (m/s)": channel.get("electron_velocity_projection_m_s"),
                        "Density (m^-3)": channel.get("electron_density_m3"),
                        "Primary fit": channel.get("fit_quality_status"),
                        "EVDF": evdf.get("analysis_status"),
                        "Projected pressure (Pa)": closure.get("directional_pressure_Pa"),
                        "1-D projected energy flux (W/m²)": closure.get("projected_kinetic_energy_flux_W_m2"),
                    })
                if channel_rows:
                    st.markdown("**Channel-resolved physical results**")
                    st.dataframe(channel_rows, width="stretch", hide_index=True)
                for index, channel in enumerate(result.get("channels", [])):
                    with st.expander(f"Channel {index} · physical fit and projected EVDF"):
                        st.markdown("**Primary physical fit**")
                        st.json({
                            key: channel.get(key) for key in (
                                "electron_temperature_eV",
                                "electron_temperature_uncertainty_eV",
                                "electron_velocity_projection_m_s",
                                "electron_velocity_projection_uncertainty_m_s",
                                "electron_density_m3",
                                "electron_density_uncertainty_m3",
                                "fit_quality_status",
                                "fit_quality_reasons",
                                "physical_parameter_covariance",
                            ) if key in channel
                        })
                        evdf = channel.get("electron_velocity_distribution") or {}
                        st.markdown("**Projected EVDF inversion**")
                        st.json({
                            key: evdf.get(key) for key in (
                                "analysis_status",
                                "fit_quality",
                                "regularization_selection",
                                "regularization_sensitivity",
                                "velocity_support_diagnostic",
                                "higher_order_moment_validity",
                                "mean_velocity_parallel_m_s",
                                "velocity_parallel_standard_deviation_m_s",
                                "directional_equivalent_temperature_eV",
                                "central_third_velocity_moment_m3_s3",
                                "central_fourth_velocity_moment_m4_s4",
                                "central_fifth_velocity_moment_m5_s5",
                                "central_sixth_velocity_moment_m6_s6",
                                "skewness",
                                "excess_kurtosis",
                                "standardized_fifth_central_moment",
                                "fifth_cumulant_m5_minus_10_mu3_mu2_m5_s5",
                                "standardized_fifth_cumulant",
                                "standardized_sixth_central_moment",
                                "standardized_sixth_cumulant",
                                "excess_sixth_standardized_central_moment",
                                "velocity_moment_covariance_order",
                                "velocity_moment_covariance",
                                "heat_flux_identifiability",
                                "projected_moment_thermodynamic_closure",
                            ) if key in evdf
                        })
                        st.markdown("**Same-spectrum spectral closure**")
                        st.json(
                            (channel.get("spectral_distribution") or {}).get(
                                "projected_evdf_spectral_moment_closure",
                                {"status": "not available for this channel/model"},
                            )
                        )
                        spectral_distribution = channel.get("spectral_distribution") or {}
                        st.markdown("**Subanalysis 81 · physical moments from the same Analysis 1 EVDF**")
                        st.json({
                            "status": spectral_distribution.get("projected_evdf_moment_status"),
                            "source": spectral_distribution.get("projected_evdf_source"),
                            "inverse_repeated": spectral_distribution.get("projected_evdf_inverse_repeated"),
                            "physical_moments": spectral_distribution.get("projected_evdf_physical_moments"),
                        })
            if selected_id == 1 and selected_analysis_id == 81:
                st.markdown("### Measured spectral-shape diagnostics")
                st.json({
                    "spectral_centroid_nm": result.get("spectral_centroid_nm"),
                    "observed_variance_nm2": result.get("observed_variance_nm2"),
                    "observed_sigma_nm": result.get("observed_sigma_nm"),
                    "spectral_skewness": result.get("spectral_skewness"),
                    "spectral_excess_kurtosis": result.get("spectral_excess_kurtosis"),
                    "gaussian_fit_parameters": result.get("gaussian_fit_parameters"),
                    "gaussian_fit_parameter_uncertainties": result.get("gaussian_fit_parameter_uncertainties"),
                    "reduced_chi_square": result.get("reduced_chi_square"),
                    "r_squared": result.get("r_squared"),
                    "spectral_moment_covariance_order": result.get("spectral_moment_covariance_order"),
                    "spectral_moment_covariance": result.get("spectral_moment_covariance"),
                    "spectral_moment_correlation": result.get("spectral_moment_correlation"),
                    "spectral_moment_covariance_scope": result.get("spectral_moment_covariance_scope"),
                })
                st.markdown("### Projected EVDF physical inference")
                projected = result.get("projected_evdf_inference")
                if projected is None:
                    st.info(
                        "No projected EVDF was requested. Supply projected_evdf_options "
                        "with an explicit velocity grid/regularization policy and scattering geometry."
                    )
                else:
                    st.markdown("**Inverse fit quality**")
                    st.json(projected.get("fit_quality", {
                        "status": "fit-quality diagnostics unavailable from this solver result"
                    }))
                    st.markdown("**Projected physical velocity moments**")
                    st.json(projected.get("projected_evdf_physical_moments", {
                        "status": "physical-moment summary unavailable"
                    }))
                    model_averaged = projected.get(
                        "model_averaged_projected_evdf_physical_moments"
                    )
                    if model_averaged is not None:
                        st.markdown("**Model-averaged projected EVDF moments**")
                        st.json({
                            "status": model_averaged.get("status"),
                            "candidate_weights": model_averaged.get("candidate_weights"),
                            "moment_covariance_scope": model_averaged.get(
                                "moment_covariance_scope"
                            ),
                            "physical_moments": model_averaged.get("physical_moments"),
                            "equations": model_averaged.get("equations"),
                            "interpretation": model_averaged.get("interpretation"),
                        })
                    physical_moments = projected.get("projected_evdf_physical_moments", {})
                    moment_order = physical_moments.get("moment_covariance_order", [])
                    moment_uncertainty = physical_moments.get("moment_standard_uncertainty") or {}
                    if moment_order:
                        st.markdown("**Physical EVDF moment values and uncertainties**")
                        moment_rows = [
                            {
                                "moment": name,
                                "value": physical_moments.get(name),
                                "1σ uncertainty": moment_uncertainty.get(name),
                            }
                            for name in moment_order
                        ]
                        st.dataframe(moment_rows, use_container_width=True, hide_index=True)
                        st.caption(
                            "Central velocity moments through sixth order are integrated "
                            "exactly for the piecewise-linear EVDF on the declared velocity "
                            "grid. The covariance retains correlations among the reported "
                            "moments and the projected random-energy moments."
                        )
                    spectral_closure = projected.get("spectral_moment_closure", {})
                    st.markdown("**Same-spectrum response-aware moment closure (orders 2–6)**")
                    st.json({
                        "status": spectral_closure.get("status"),
                        "centroid_closure_residual_nm": spectral_closure.get("centroid_closure_residual_nm"),
                        "variance_closure_residual_nm2": spectral_closure.get("variance_closure_residual_nm2"),
                        "higher_order_moment_closure": spectral_closure.get(
                            "higher_order_moment_closure",
                            {"status": "not available from this solver result"},
                        ),
                    })
                    st.markdown("**EVDF inverse numerical contract**")
                    st.write({
                        "velocity_moment_quadrature": projected.get("velocity_moment_quadrature"),
                        "velocity_moment_covariance_shape": (
                            None if projected.get("velocity_moment_covariance") is None
                            else projected["velocity_moment_covariance"].shape
                        ),
                        "moment_covariance_order": projected.get("velocity_moment_covariance_order"),
                        "moment_uncertainty_status": projected.get("velocity_moment_uncertainty_status"),
                    })
                    relativistic_moments = physical_moments.get("relativistic_lab_frame_moments")
                    if relativistic_moments is not None:
                        st.markdown("**Relativistic laboratory-frame kinetic moments**")
                        st.write({
                            "mean_kinetic_energy_eV": relativistic_moments.get("mean_kinetic_energy_eV"),
                            "mean_lorentz_factor": relativistic_moments.get("mean_lorentz_factor"),
                            "kinetic_energy_flux_per_density_W_m": relativistic_moments.get("kinetic_energy_flux_per_density_W_m"),
                            "moment_standard_uncertainty": relativistic_moments.get("moment_standard_uncertainty"),
                            "heat_flux_status": relativistic_moments.get("heat_flux_status"),
                        })
                        st.caption(
                            "This is the exact laboratory-frame kinetic-energy flux of the "
                            "one-dimensional projected marginal. It is not the comoving "
                            "three-dimensional relativistic heat flux."
                        )
                    st.markdown("**Identifiability and regularization sensitivity**")
                    st.json({
                        "identifiability": projected.get("identifiability"),
                        "regularization_selection": projected.get("regularization_selection"),
                        "regularization_sensitivity": projected.get("regularization_sensitivity"),
                    })
            st.write(result)
        except Exception as exc:
            st.error(f"Registered workflow execution failed: {type(exc).__name__}: {exc}")

    if contract.get("limitations"):
        st.caption(
            "Execution success does not remove the model limitations listed above; "
            "interpret results only within the declared physical and statistical scope."
        )
