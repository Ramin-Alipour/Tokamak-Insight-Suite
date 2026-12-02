"""Spectral-shape diagnostics linked to the canonical calibrated Thomson fit.

This module characterizes the measured spectral distribution after an explicit
background specification. A measured response matrix is used as a forward
operator in the Gaussian shape fit. Reported moments and widths describe the
measured spectrum; no scalar-width deconvolution, instrument-width subtraction,
or response correction is performed. The module does not infer an arbitrary
electron velocity distribution from moments; physical plasma parameters are
extracted by the canonical physical forward model.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from tis.physics.shared.thomson_identifiability import spectral_distribution_identifiability


def _vector(values, name, *, minimum=9):
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size < minimum:
        raise ValueError(f"{name} must be a one-dimensional array with at least {minimum} samples")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values, not booleans or strings")
    arr = raw.astype(float, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _gaussian_background(x, amplitude, center, sigma, intercept, slope):
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2) + intercept + slope * (x - center)


def _trapz(y, x):
    integrate = getattr(np, "trapezoid", None)
    return integrate(y, x) if integrate is not None else np.trapz(y, x)


def _wavelength_bin_widths(x):
    axis = np.asarray(x, dtype=float)
    if axis.ndim != 1 or axis.size < 2 or np.any(~np.isfinite(axis)) or np.any(np.diff(axis) <= 0.0):
        raise ValueError("wavelength axis must be finite, one-dimensional and strictly increasing")
    edges = np.empty(axis.size+1, dtype=float)
    edges[1:-1] = 0.5*(axis[:-1]+axis[1:])
    edges[0] = axis[0]-0.5*(axis[1]-axis[0])
    edges[-1] = axis[-1]+0.5*(axis[-1]-axis[-2])
    widths = np.diff(edges)
    if np.any(widths <= 0.0):
        raise ValueError("wavelength axis must define positive bin widths")
    return widths


def _piecewise_linear_moment_weights(velocity_m_s, power, center_m_s=0.0):
    """Integrate each nodal hat basis times (v-center)**power exactly.

    The reconstructed EVDF is piecewise linear between velocity nodes. A
    four-point Gauss-Legendre rule integrates its product with powers through
    sixth order exactly (the highest polynomial degree is seven). The
    zeroth-order weights reduce to the trapezoidal normalization weights.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    if (velocity.ndim != 1 or velocity.size < 2
            or not np.all(np.isfinite(velocity))
            or np.any(np.diff(velocity) <= 0.0)):
        raise ValueError("velocity grid must be finite, strictly increasing and contain at least two nodes")
    if isinstance(power, (bool, np.bool_)) or not isinstance(power, (int, np.integer)) or not 0 <= int(power) <= 6:
        raise ValueError("piecewise-linear EVDF moment power must be an integer from zero to six")
    center = float(center_m_s)
    if not np.isfinite(center):
        raise ValueError("moment center must be finite")
    # The interval integrand is a polynomial of degree power+1.  Four
    # Gauss-Legendre nodes integrate it exactly through degree seven (power 6).
    nodes, quadrature = np.polynomial.legendre.leggauss(4)
    result = np.zeros(velocity.size, dtype=float)
    for index, (left, right) in enumerate(zip(velocity[:-1], velocity[1:])):
        half_width = 0.5 * (right - left)
        midpoint = 0.5 * (right + left)
        points = midpoint + half_width * nodes
        left_basis = (right - points) / (right - left)
        right_basis = (points - left) / (right - left)
        weighted_power = half_width * quadrature * (points - center) ** int(power)
        result[index] += float(weighted_power @ left_basis)
        result[index + 1] += float(weighted_power @ right_basis)
    return result


def _projected_evdf_physical_moments(
    velocity_m_s, probability_density_s_per_m, covariance=None, *,
    electron_density_m3=None, electron_density_uncertainty_m3=None,
    electron_density_mu3_cross_covariance_s_minus3=None,
    electron_density_variance_cross_covariance_m_minus1_s_minus2=None,
):
    """Return physical moments of a normalized q-parallel EVDF and their covariance.

    The reported moments are one-dimensional scattering-vector marginal
    moments. They are not the full 3-D electron heat flux or a 3-D EVDF.
    The EVDF is treated as piecewise linear between nodes; polynomial moments
    through sixth order are integrated exactly on each segment with
    four-point Gauss-Legendre quadrature. Normalization remains the same
    composite trapezoidal integral used by the inverse solver.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    density = np.asarray(probability_density_s_per_m, dtype=float)
    if (velocity.ndim != 1 or density.shape != velocity.shape or velocity.size < 3
            or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(density))
            or np.any(np.diff(velocity) <= 0.0) or np.any(density < 0.0)):
        raise ValueError("projected EVDF moments require matching finite non-negative density and increasing velocity vectors")
    intervals = np.diff(velocity)
    weights = np.empty_like(velocity)
    weights[0] = 0.5 * intervals[0]
    weights[-1] = 0.5 * intervals[-1]
    weights[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    normalization = float(weights @ density)
    if not np.isfinite(normalization) or normalization <= np.finfo(float).tiny:
        raise ValueError("projected EVDF has no positive finite probability integral")

    # Integrate the piecewise-linear EVDF against powers of velocity exactly.
    # Applying trapezoidal quadrature to (v-u)^k*f(v) is not exact for k>0,
    # even though the trapezoid rule exactly normalizes a piecewise-linear f.
    first_weights = _piecewise_linear_moment_weights(velocity, 1)
    m1 = float(first_weights @ density) / normalization
    centered_velocity = velocity - m1
    variance_weights = _piecewise_linear_moment_weights(velocity, 2, m1)
    third_weights = _piecewise_linear_moment_weights(velocity, 3, m1)
    fourth_weights = _piecewise_linear_moment_weights(velocity, 4, m1)
    fifth_weights = _piecewise_linear_moment_weights(velocity, 5, m1)
    sixth_weights = _piecewise_linear_moment_weights(velocity, 6, m1)
    variance = float(variance_weights @ density) / normalization
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("projected EVDF has non-positive velocity variance")
    sigma = float(np.sqrt(variance))
    mu3 = float(third_weights @ density) / normalization
    mu4 = float(fourth_weights @ density) / normalization
    mu5 = float(fifth_weights @ density) / normalization
    mu6 = float(sixth_weights @ density) / normalization
    skewness = mu3 / sigma**3
    excess_kurtosis = mu4 / variance**2 - 3.0
    standardized_fifth = mu5 / variance**2.5
    standardized_sixth = mu6 / variance**3
    legacy_excess_sixth = standardized_sixth - 15.0
    # The sixth standardized cumulant is not mu6/sigma^6 - 15 except
    # for a symmetric distribution with zero skewness and Gaussian-like
    # fourth moment.  The general cumulant includes mu4 and mu3 terms.
    standardized_sixth_cumulant = (
        standardized_sixth
        - 15.0 * mu4 / variance**2
        - 10.0 * mu3**2 / variance**3
        + 30.0
    )
    electron_mass = 9.1093837139e-31
    elementary_charge = 1.602176634e-19
    moment_order = (
        "mean_velocity_parallel_m_s",
        "velocity_parallel_variance_m2_s2",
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
        "mean_random_kinetic_energy_parallel_eV",
        "random_kinetic_energy_parallel_variance_eV2",
    )
    moment_covariance = None
    moment_standard_uncertainty = None
    if covariance is not None:
        cov = np.asarray(covariance, dtype=float)
        if cov.shape != (velocity.size, velocity.size) or not np.all(np.isfinite(cov)):
            raise ValueError("projected EVDF covariance must be finite and square on the velocity grid")
        covariance_scale = max(float(np.max(np.abs(cov))), np.finfo(float).tiny)
        if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-12*covariance_scale):
            raise ValueError("projected EVDF covariance must be symmetric")
        # The fitted EVDF is normalized: p_i = f_i / (w @ f).
        # Therefore every normalized moment derivative must include the
        # derivative of the normalization. Omitting it biases all propagated
        # moment uncertainties, especially mean/shape moments.
        inverse_normalization = 1.0 / normalization
        mean_gradient = (
            first_weights - m1 * weights
        ) * inverse_normalization
        variance_gradient = (
            variance_weights - variance * weights
        ) * inverse_normalization
        sigma_gradient = variance_gradient / (2.0 * sigma)
        temperature_gradient = (
            electron_mass / elementary_charge
        ) * variance_gradient
        mu3_gradient = (
            third_weights - mu3 * weights
        ) * inverse_normalization - 3.0 * variance * mean_gradient
        mu4_gradient = (
            fourth_weights - mu4 * weights
        ) * inverse_normalization - 4.0 * mu3 * mean_gradient
        mu5_gradient = (
            fifth_weights - mu5 * weights
        ) * inverse_normalization - 5.0 * mu4 * mean_gradient
        mu6_gradient = (
            sixth_weights - mu6 * weights
        ) * inverse_normalization - 6.0 * mu5 * mean_gradient
        skewness_gradient = (
            mu3_gradient / variance**1.5
            - 1.5 * mu3 * variance_gradient / variance**2.5
        )
        kurtosis_gradient = (
            mu4_gradient / variance**2
            - 2.0 * mu4 * variance_gradient / variance**3
        )
        standardized_fifth_gradient = (
            mu5_gradient / variance**2.5
            - 2.5 * mu5 * variance_gradient / variance**3.5
        )
        # The fifth cumulant removes the Gaussian pair-contraction term:
        # kappa_5 = mu_5 - 10 mu_3 mu_2.  Keep it distinct from mu_5.
        fifth_cumulant = mu5 - 10.0 * mu3 * variance
        fifth_cumulant_gradient = (
            mu5_gradient
            - 10.0 * (variance * mu3_gradient + mu3 * variance_gradient)
        )
        standardized_fifth_cumulant_gradient = (
            fifth_cumulant_gradient / variance**2.5
            - 2.5 * fifth_cumulant * variance_gradient / variance**3.5
        )
        standardized_sixth_gradient = (
            mu6_gradient / variance**3
            - 3.0 * mu6 * variance_gradient / variance**4
        )
        standardized_sixth_cumulant_gradient = (
            standardized_sixth_gradient
            - 15.0 * (
                mu4_gradient / variance**2
                - 2.0 * mu4 * variance_gradient / variance**3
            )
            - 20.0 * mu3 * mu3_gradient / variance**3
            + 30.0 * mu3**2 * variance_gradient / variance**4
        )
        # E_q = m_e (v_q-u_q)^2/(2e).  These are random-energy
        # moments of the projected marginal, not 3-D electron moments.
        energy_per_velocity_squared = electron_mass / (2.0 * elementary_charge)
        mean_energy_gradient = energy_per_velocity_squared * variance_gradient
        energy_variance_gradient = energy_per_velocity_squared**2 * (
            mu4_gradient - 2.0 * variance * variance_gradient
        )
        jacobian = np.vstack((
            mean_gradient, variance_gradient, sigma_gradient, temperature_gradient,
            mu3_gradient, mu4_gradient, mu5_gradient, mu6_gradient,
            skewness_gradient, kurtosis_gradient,
            standardized_fifth_gradient, fifth_cumulant_gradient,
            standardized_fifth_cumulant_gradient, standardized_sixth_gradient,
            standardized_sixth_cumulant_gradient,
            mean_energy_gradient, energy_variance_gradient,
        ))
        moment_covariance = jacobian @ cov @ jacobian.T
        moment_covariance = 0.5*(moment_covariance + moment_covariance.T)
        eigenvalues = np.linalg.eigvalsh(cov)
        psd_tolerance = 1.0e-10 * max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        if float(eigenvalues.min()) < -psd_tolerance:
            raise ValueError("projected EVDF covariance must be positive semidefinite")
        if not np.all(np.isfinite(moment_covariance)):
            raise ValueError("projected EVDF physical-moment covariance is not finite")
        moment_standard_uncertainty = {
            name: float(np.sqrt(max(float(moment_covariance[i, i]), 0.0)))
            for i, name in enumerate(moment_order)
        }
        # The historical Gaussian-reference offset differs from the
        # standardized sixth central moment only by a constant (15), so its
        # standard uncertainty is identical and is exposed under the legacy key.
        moment_standard_uncertainty[
            "excess_sixth_standardized_central_moment"
        ] = moment_standard_uncertainty["standardized_sixth_central_moment"]
    # A one-dimensional projected EVDF identifies only the parallel
    # kinetic-energy-flux contribution.  It does NOT identify the complete
    # 3-D heat flux, whose integrand also contains the perpendicular energy.
    # With an independently supplied density, the identifiable 1-D component
    # is q_parallel^(1D) = (m_e n_e / 2) * mu_3,parallel.
    projected_heat_flux = None
    projected_heat_flux_uncertainty = None
    if electron_density_m3 is None and electron_density_uncertainty_m3 is not None:
        raise ValueError(
            "electron_density_uncertainty_m3 requires an independently supplied electron_density_m3"
        )
    if electron_density_m3 is None and electron_density_mu3_cross_covariance_s_minus3 is not None:
        raise ValueError(
            "electron_density_mu3_cross_covariance_s_minus3 requires an independently supplied electron_density_m3"
        )
    heat_flux_per_density = 0.5 * electron_mass * mu3
    heat_flux_per_density_uncertainty = None
    if covariance is not None:
        mu3_index = moment_order.index("central_third_velocity_moment_m3_s3")
        heat_flux_per_density_uncertainty = float(
            0.5 * electron_mass
            * np.sqrt(max(float(moment_covariance[mu3_index, mu3_index]), 0.0))
        )
    if electron_density_m3 is not None:
        if (isinstance(electron_density_m3, (bool, np.bool_))
                or not isinstance(electron_density_m3, (int, float, np.integer, np.floating))
                or not np.isfinite(electron_density_m3)
                or float(electron_density_m3) <= 0.0):
            raise ValueError("electron_density_m3 must be a positive finite scalar")
        density_value = float(electron_density_m3)
        density_uncertainty = 0.0
        if electron_density_uncertainty_m3 is not None:
            if (isinstance(electron_density_uncertainty_m3, (bool, np.bool_))
                    or not isinstance(electron_density_uncertainty_m3, (int, float, np.integer, np.floating))
                    or not np.isfinite(electron_density_uncertainty_m3)
                    or float(electron_density_uncertainty_m3) < 0.0):
                raise ValueError("electron_density_uncertainty_m3 must be a finite non-negative scalar")
            density_uncertainty = float(electron_density_uncertainty_m3)
        projected_heat_flux = density_value * heat_flux_per_density
        if electron_density_mu3_cross_covariance_s_minus3 is not None:
            cross_covariance_value = electron_density_mu3_cross_covariance_s_minus3
            if (
                isinstance(cross_covariance_value, (bool, np.bool_))
                or not isinstance(cross_covariance_value, (int, float, np.integer, np.floating))
                or not np.isfinite(cross_covariance_value)
            ):
                raise ValueError(
                    "electron_density_mu3_cross_covariance_s_minus3 must be a finite real scalar"
                )
            if covariance is None or electron_density_uncertainty_m3 is None:
                raise ValueError(
                    "density–EVDF cross-covariance requires both EVDF covariance and electron_density_uncertainty_m3"
                )
            mu3_index = moment_order.index("central_third_velocity_moment_m3_s3")
            mu3_variance = float(moment_covariance[mu3_index, mu3_index])
            density_variance = density_uncertainty**2
            cross_limit = np.sqrt(max(density_variance * mu3_variance, 0.0))
            cross_scale = max(cross_limit, abs(float(cross_covariance_value)), np.finfo(float).tiny)
            if abs(float(cross_covariance_value)) > cross_limit + 1.0e-10 * cross_scale:
                raise ValueError(
                    "electron_density_mu3_cross_covariance_s_minus3 violates the joint density/EVDF covariance PSD bound"
                )
            cross_term = 2.0 * density_value * mu3 * float(cross_covariance_value)
        else:
            mu3_index = moment_order.index("central_third_velocity_moment_m3_s3")
            mu3_variance = (
                float(moment_covariance[mu3_index, mu3_index])
                if covariance is not None else None
            )
            cross_term = 0.0
        if mu3_variance is not None:
            heat_flux_variance = (0.5 * electron_mass)**2 * (
                density_value**2 * mu3_variance
                + mu3**2 * density_uncertainty**2
                + cross_term
            )
            variance_scale = (0.5 * electron_mass)**2 * max(
                density_value**2 * mu3_variance
                + mu3**2 * density_uncertainty**2
                + abs(cross_term),
                np.finfo(float).tiny,
            )
            if heat_flux_variance < -1.0e-10 * variance_scale:
                raise ValueError("joint density/EVDF covariance produced a negative heat-flux variance")
            projected_heat_flux_uncertainty = float(np.sqrt(max(heat_flux_variance, 0.0)))

    # P_qq is the second central moment of the q-parallel marginal, not a 3-D pressure trace.
    projected_parallel_pressure = None
    projected_parallel_pressure_uncertainty = None
    pressure_uncertainty_assumption = "unavailable_without_evdf_covariance"
    if electron_density_variance_cross_covariance_m_minus1_s_minus2 is not None:
        if electron_density_m3 is None:
            raise ValueError("electron_density_variance_cross_covariance_m_minus1_s_minus2 requires an independently supplied electron_density_m3")
        if electron_density_uncertainty_m3 is None or covariance is None:
            raise ValueError("density/variance cross-covariance requires electron_density_uncertainty_m3 and EVDF covariance")
        cross_pressure = electron_density_variance_cross_covariance_m_minus1_s_minus2
        if (isinstance(cross_pressure, (bool, np.bool_)) or not isinstance(cross_pressure, (int, float, np.integer, np.floating)) or not np.isfinite(cross_pressure)):
            raise ValueError("electron_density_variance_cross_covariance_m_minus1_s_minus2 must be a finite real scalar")
    else:
        cross_pressure = 0.0
    if electron_density_m3 is not None:
        density_value = float(electron_density_m3)
        density_uncertainty = float(electron_density_uncertainty_m3 or 0.0)
        projected_parallel_pressure = electron_mass * density_value * variance
        variance_index = moment_order.index("velocity_parallel_variance_m2_s2")
        variance_variance = float(moment_covariance[variance_index, variance_index]) if moment_covariance is not None else None
        if variance_variance is not None:
            cross_limit = np.sqrt(max(density_uncertainty**2 * variance_variance, 0.0))
            cross_scale = max(cross_limit, abs(float(cross_pressure)), np.finfo(float).tiny)
            if abs(float(cross_pressure)) > cross_limit + 1.0e-10 * cross_scale:
                raise ValueError("electron-density/EVDF-variance cross-covariance violates the joint covariance PSD bound")
            pressure_variance = electron_mass**2 * (density_value**2 * variance_variance + variance**2 * density_uncertainty**2 + 2.0 * density_value * variance * float(cross_pressure))
            pressure_scale = electron_mass**2 * max(density_value**2 * variance_variance + variance**2 * density_uncertainty**2 + 2.0 * abs(density_value * variance * float(cross_pressure)), np.finfo(float).tiny)
            if pressure_variance < -1.0e-10 * pressure_scale:
                raise ValueError("joint density/EVDF covariance produced a negative projected-pressure variance")
            projected_parallel_pressure_uncertainty = float(np.sqrt(max(pressure_variance, 0.0)))
            if electron_density_uncertainty_m3 is None:
                pressure_uncertainty_assumption = "evdf_variance_only_density_uncertainty_not_supplied"
            elif cross_pressure != 0.0:
                pressure_uncertainty_assumption = "joint_density_evdf_variance_covariance"
            else:
                pressure_uncertainty_assumption = "first_order_independent_density_and_evdf_variance"

    # Build the *joint* covariance of the independently supplied density and
    # the two EVDF moments used by P_qq and q_q^(1D). Pairwise Cauchy bounds
    # alone do not guarantee that a 3-variable covariance is positive
    # semidefinite. The off-diagonal Cov(sigma_q^2, mu_3,q) is already present
    # in the full EVDF moment covariance and must be retained.
    projected_moment_joint_covariance = None
    projected_output_joint_covariance = None
    projected_output_joint_standard_uncertainty = None
    projected_output_covariance_order = (
        "parallel_projected_pressure_Pa",
        "parallel_projected_heat_flux_W_m2",
    )
    if electron_density_m3 is not None and moment_covariance is not None:
        variance_index = moment_order.index("velocity_parallel_variance_m2_s2")
        mu3_index = moment_order.index("central_third_velocity_moment_m3_s3")
        variance_variance = float(moment_covariance[variance_index, variance_index])
        mu3_variance = float(moment_covariance[mu3_index, mu3_index])
        variance_mu3_covariance = float(
            moment_covariance[variance_index, mu3_index]
        )
        density_variance = float(electron_density_uncertainty_m3 or 0.0) ** 2
        density_variance_cross = float(
            electron_density_variance_cross_covariance_m_minus1_s_minus2 or 0.0
        )
        density_mu3_cross = float(
            electron_density_mu3_cross_covariance_s_minus3 or 0.0
        )
        projected_moment_joint_covariance = np.array([
            [density_variance, density_variance_cross, density_mu3_cross],
            [density_variance_cross, variance_variance, variance_mu3_covariance],
            [density_mu3_cross, variance_mu3_covariance, mu3_variance],
        ], dtype=float)
        projected_moment_joint_covariance = 0.5 * (
            projected_moment_joint_covariance
            + projected_moment_joint_covariance.T
        )
        joint_eigenvalues = np.linalg.eigvalsh(
            projected_moment_joint_covariance
        )
        joint_scale = max(
            float(np.max(np.abs(joint_eigenvalues))),
            np.finfo(float).tiny,
        )
        if float(joint_eigenvalues.min()) < -1.0e-10 * joint_scale:
            raise ValueError(
                "joint density/EVDF (variance, third-moment) covariance "
                "must be positive semidefinite; pairwise covariance bounds "
                "are not sufficient"
            )
        density_value = float(electron_density_m3)
        output_jacobian = np.array([
            [
                electron_mass * variance,
                electron_mass * density_value,
                0.0,
            ],
            [
                0.5 * electron_mass * mu3,
                0.0,
                0.5 * electron_mass * density_value,
            ],
        ], dtype=float)
        projected_output_joint_covariance = (
            output_jacobian
            @ projected_moment_joint_covariance
            @ output_jacobian.T
        )
        projected_output_joint_covariance = 0.5 * (
            projected_output_joint_covariance
            + projected_output_joint_covariance.T
        )
        output_eigenvalues = np.linalg.eigvalsh(
            projected_output_joint_covariance
        )
        output_scale = max(
            float(np.max(np.abs(output_eigenvalues))),
            np.finfo(float).tiny,
        )
        if float(output_eigenvalues.min()) < -1.0e-10 * output_scale:
            raise ValueError(
                "joint projected pressure/heat-flux covariance is not positive semidefinite"
            )
        projected_output_joint_standard_uncertainty = np.sqrt(
            np.maximum(np.diag(projected_output_joint_covariance), 0.0)
        )

    # Convert the inferred q-parallel velocity marginal into its cumulative
    # random kinetic-energy distribution. For E in eV,
    # v_E=sqrt(2 e E/m_e) and F_q(E)=integral[u_q-v_E,u_q+v_E] f_q(v) dv.
    # A CDF avoids the integrable E^(-1/2) Jacobian singularity at E=0.
    from scipy.constants import elementary_charge as _elementary_charge
    # Keep the energy coordinate deterministic with respect to the fitted
    # EVDF. The full velocity-grid span bounds |v-u_q| for every normalized
    # non-negative distribution on this grid; a mean-dependent endpoint
    # would itself move under perturbations and needs a separate x-axis
    # covariance contract.
    energy_max_eV = (
        0.5 * electron_mass / _elementary_charge
        * (velocity[-1] - velocity[0])**2
    )
    energy_grid_eV = np.linspace(0.0, energy_max_eV, velocity.size)

    def _interval_quadrature_weights(lower, upper):
        """Integrate the piecewise-linear EVDF over [lower, upper]."""
        coefficients = np.zeros(velocity.size, dtype=float)
        if upper <= lower:
            return coefficients
        for index, (left, right) in enumerate(zip(velocity[:-1], velocity[1:])):
            a = max(float(lower), float(left))
            b = min(float(upper), float(right))
            if b <= a:
                continue
            width = right - left
            t0 = (a - left) / width
            t1 = (b - left) / width
            quadratic_area = 0.5 * (t1*t1 - t0*t0)
            coefficients[index] += width * ((t1-t0) - quadratic_area)
            coefficients[index+1] += width * quadratic_area
        return coefficients

    energy_cdf_jacobian = np.zeros((energy_grid_eV.size, velocity.size))
    energy_cdf = np.zeros(energy_grid_eV.size)
    for index, energy_eV in enumerate(energy_grid_eV):
        speed = np.sqrt(
            2.0 * _elementary_charge * float(energy_eV) / electron_mass
        )
        lower_raw = m1 - speed
        upper_raw = m1 + speed
        lower = max(float(velocity[0]), lower_raw)
        upper = min(float(velocity[-1]), upper_raw)
        interval_weights = _interval_quadrature_weights(lower, upper)
        raw_integral = float(interval_weights @ density)
        energy_cdf[index] = raw_integral / normalization
        if covariance is not None:
            # F(E)=I(E,u_q)/(w.f). Include normalization and the inferred
            # centre derivative because the energy interval moves with u_q.
            gradient = (
                interval_weights - energy_cdf[index] * weights
            ) / normalization
            upper_density = (
                float(np.interp(upper, velocity, density))
                if upper_raw < velocity[-1] else 0.0
            )
            lower_density = (
                float(np.interp(lower, velocity, density))
                if lower_raw > velocity[0] else 0.0
            )
            d_integral_d_mean = upper_density - lower_density
            energy_cdf_jacobian[index] = (
                gradient
                + (d_integral_d_mean / normalization) * mean_gradient
            )
    energy_cdf = np.maximum.accumulate(np.clip(energy_cdf, 0.0, 1.0))
    energy_cdf[-1] = 1.0
    energy_cdf_covariance = None
    energy_cdf_standard_uncertainty = None
    if covariance is not None:
        energy_cdf_covariance = (
            energy_cdf_jacobian @ cov @ energy_cdf_jacobian.T
        )
        energy_cdf_covariance = 0.5 * (
            energy_cdf_covariance + energy_cdf_covariance.T
        )
        if not np.all(np.isfinite(energy_cdf_covariance)):
            raise ValueError("projected EVDF energy-CDF covariance is not finite")
        energy_cdf_standard_uncertainty = np.sqrt(
            np.maximum(np.diag(energy_cdf_covariance), 0.0)
        )

    return {
        "status": "moments_with_covariance" if covariance is not None else "moments_only_covariance_unavailable",
        "velocity_projection": "q_parallel_one_dimensional_marginal",
        "normalization": normalization,
        "projected_parallel_kinetic_energy_cdf_eV": {
            "energy_grid_eV": energy_grid_eV,
            "cumulative_probability": energy_cdf,
            "cumulative_probability_covariance": energy_cdf_covariance,
            "cumulative_probability_standard_uncertainty": energy_cdf_standard_uncertainty,
            "covariance_order": "energy_grid_eV",
            "definition": "F_q(E)=integral_[u_q-sqrt(2*e*E/m_e)]^[u_q+sqrt(2*e*E/m_e)] f_q(v) dv",
            "energy_reference": "kinetic energy in the q-parallel random velocity relative to inferred mean flow",
            "distribution_scope": "one_dimensional_projected_parallel_energy_only",
            "jacobian_note": "CDF representation avoids the integrable E^(-1/2) singularity in the transformed pointwise energy density at E=0",
        },
        "mean_velocity_parallel_m_s": m1,
        "velocity_parallel_variance_m2_s2": variance,
        "velocity_parallel_standard_deviation_m_s": sigma,
        "directional_equivalent_temperature_eV": electron_mass*variance/elementary_charge,
        "central_third_velocity_moment_m3_s3": mu3,
        "central_fourth_velocity_moment_m4_s4": mu4,
        "central_fifth_velocity_moment_m5_s5": mu5,
        "central_sixth_velocity_moment_m6_s6": mu6,
        "skewness": float(skewness),
        "excess_kurtosis": float(excess_kurtosis),
        "standardized_fifth_central_moment": float(standardized_fifth),
        "fifth_cumulant_m5_minus_10_mu3_mu2_m5_s5": float(mu5 - 10.0 * mu3 * variance),
        "standardized_fifth_cumulant": float((mu5 - 10.0 * mu3 * variance) / variance**2.5),
        "standardized_sixth_central_moment": float(standardized_sixth),
        "standardized_sixth_cumulant": float(standardized_sixth_cumulant),
        # Preserve the historical Gaussian-reference offset without calling it
        # a cumulant; the mathematically complete cumulant has its own key.
        "excess_sixth_standardized_central_moment": float(legacy_excess_sixth),
        "parallel_projected_heat_flux_per_density_W_m": float(heat_flux_per_density),
        "parallel_projected_heat_flux_per_density_standard_uncertainty_W_m": heat_flux_per_density_uncertainty,
        "parallel_projected_heat_flux_W_m2": (
            None if projected_heat_flux is None else float(projected_heat_flux)
        ),
        "parallel_projected_heat_flux_standard_uncertainty_W_m2": projected_heat_flux_uncertainty,
        "parallel_projected_pressure_Pa": projected_parallel_pressure,
        "parallel_projected_pressure_standard_uncertainty_Pa": projected_parallel_pressure_uncertainty,
        "parallel_pressure_uncertainty_assumption": pressure_uncertainty_assumption,
        "parallel_pressure_heat_flux_joint_covariance": projected_output_joint_covariance,
        "parallel_pressure_heat_flux_joint_covariance_order": list(projected_output_covariance_order),
        "parallel_pressure_heat_flux_joint_standard_uncertainty": projected_output_joint_standard_uncertainty,
        "density_evdf_moment_joint_covariance_order": (
            "electron_density_m3",
            "velocity_parallel_variance_m2_s2",
            "central_third_velocity_moment_m3_s3",
        ),
        "density_evdf_moment_joint_covariance": projected_moment_joint_covariance,
        "parallel_pressure_heat_flux_covariance_interpretation": (
            "First-order joint delta-method covariance retaining Cov(n_e, sigma_q^2), "
            "Cov(n_e, mu_3,q), and Cov(sigma_q^2, mu_3,q); density cross-covariances "
            "not supplied by the caller are treated as zero, never inferred."
        ),
        "parallel_pressure_density_input_m3": None if electron_density_m3 is None else float(electron_density_m3),
        "parallel_pressure_density_variance_cross_covariance_m_minus1_s_minus2": None if electron_density_variance_cross_covariance_m_minus1_s_minus2 is None else float(electron_density_variance_cross_covariance_m_minus1_s_minus2),
        "heat_flux_density_input_m3": (
            None if electron_density_m3 is None else float(electron_density_m3)
        ),
        "heat_flux_density_uncertainty_input_m3": (
            None if electron_density_uncertainty_m3 is None
            else float(electron_density_uncertainty_m3)
        ),
        "heat_flux_density_mu3_cross_covariance_input_s_minus3": (
            None if electron_density_mu3_cross_covariance_s_minus3 is None
            else float(electron_density_mu3_cross_covariance_s_minus3)
        ),
        "heat_flux_physical_scope": (
            "one_dimensional_parallel_kinetic_energy_flux_component_only; "
            "not_the_full_three_dimensional_electron_heat_flux"
        ),
        "mean_random_kinetic_energy_parallel_eV": float(
            electron_mass * variance / (2.0 * elementary_charge)
        ),
        "random_kinetic_energy_parallel_variance_eV2": float(
            (electron_mass / (2.0 * elementary_charge))**2
            * (mu4 - variance**2)
        ),
        "equations": {
            "mean": "u_q = integral(v_q f_q(v_q) dv_q)",
            "variance": "sigma_q^2 = integral((v_q-u_q)^2 f_q(v_q) dv_q)",
            "directional_temperature": "T_eq,q[eV] = (m_e/e) sigma_q^2",
            "parallel_projected_pressure": "P_qq = m_e n_e sigma_q^2; independent density required; q-direction component only",
            "parallel_projected_pressure_variance": "Var(P_qq) = m_e^2 [n_e^2 Var(sigma_q^2) + sigma_q^4 Var(n_e) + 2 n_e sigma_q^2 Cov(n_e,sigma_q^2)]",
            "joint_pressure_heat_flux_covariance": "Cov([P_qq,q_q^(1D)]) = J Cov([n_e,sigma_q^2,mu_3,q]) J^T; J = [[m_e sigma_q^2,m_e n_e,0],[m_e mu_3,q/2,0,m_e n_e/2]] with the final row interpreted over [n_e,sigma_q^2,mu_3,q]",
            "third_central": "mu_3,q = integral((v_q-u_q)^3 f_q(v_q) dv_q)",
            "fourth_central": "mu_4,q = integral((v_q-u_q)^4 f_q(v_q) dv_q)",
            "fifth_central": "mu_5,q = integral((v_q-u_q)^5 f_q(v_q) dv_q)",
            "sixth_central": "mu_6,q = integral((v_q-u_q)^6 f_q(v_q) dv_q)",
            "standardized_fifth": "lambda_5,q = mu_5,q / sigma_q^5",
            "fifth_cumulant": "kappa_5,q = mu_5,q - 10 mu_3,q sigma_q^2",
            "standardized_fifth_cumulant": "kappa_5,q / sigma_q^5",
            "standardized_sixth_central_moment": "m_6,q = mu_6,q / sigma_q^6",
            "standardized_sixth_cumulant": "kappa_6,q/sigma_q^6 = mu_6,q/sigma_q^6 - 15 mu_4,q/sigma_q^4 - 10 mu_3,q^2/sigma_q^6 + 30",
            "legacy_excess_sixth": "legacy_excess_sixth = mu_6,q/sigma_q^6 - 15; Gaussian-reference offset only, not the sixth cumulant",
            "skewness": "gamma_1,q = mu_3,q/sigma_q^3",
            "excess_kurtosis": "gamma_2,q = mu_4,q/sigma_q^4 - 3",
            "mean_random_energy": "mean(E_q) = (m_e/(2e)) sigma_q^2 = T_eq,q/2",
            "random_energy_variance": "Var(E_q) = (m_e/(2e))^2 (mu_4,q - sigma_q^4)",
            "parallel_projected_heat_flux_per_density": "q_q^(1D)/n_e = (m_e/2) mu_3,q",
            "parallel_projected_heat_flux": "q_q^(1D) = (m_e*n_e/2) mu_3,q; this omits the perpendicular-energy term in the full 3-D heat-flux integral",
            "parallel_projected_heat_flux_variance": "Var(q_q^(1D)) = (m_e/2)^2 [n_e^2 Var(mu_3,q) + mu_3,q^2 Var(n_e) + 2 n_e mu_3,q Cov(n_e,mu_3,q)]",
        },
        "moment_covariance_order": list(moment_order),
        "moment_covariance": moment_covariance,
        "moment_standard_uncertainty": moment_standard_uncertainty,
        "random_energy_moment_covariance": (
            None if moment_covariance is None else moment_covariance[
                np.ix_(
                    [
                        moment_order.index("mean_random_kinetic_energy_parallel_eV"),
                        moment_order.index("random_kinetic_energy_parallel_variance_eV2"),
                    ],
                    [
                        moment_order.index("mean_random_kinetic_energy_parallel_eV"),
                        moment_order.index("random_kinetic_energy_parallel_variance_eV2"),
                    ],
                )
            ]
        ),
        "random_energy_moment_standard_uncertainty": (
            None if moment_standard_uncertainty is None else {
                name: moment_standard_uncertainty[name]
                for name in (
                    "mean_random_kinetic_energy_parallel_eV",
                    "random_kinetic_energy_parallel_variance_eV2",
                )
            }
        ),
        "heat_flux_identifiability": {
            "status": "not_identified_from_single_projected_marginal",
            "available_projected_moment": "central_third_velocity_moment_m3_s3",
            "reason": "The 3-D parallel heat flux requires the perpendicular kinetic-energy contribution conditional on v_parallel; a 1-D projected third central moment alone is insufficient.",
        },
    }




def _model_averaged_projected_evdf_moments(velocity_grid_m_s, model_selection):
    """Propagate candidate-family EVDF uncertainty into physical moments.

    The model-averaged density is the Akaike-weighted mixture
    f_bar(v)=sum_m w_m f_m(v). Its moments are evaluated from that mixture,
    not by averaging nonlinear moments of the candidate distributions.
    The supplied covariance is propagated with the exact piecewise-linear
    moment Jacobian. If within-family covariance is unavailable, the result
    is explicitly labelled between-family-only rather than a total error.
    """
    if not isinstance(model_selection, dict):
        return None
    averaged_raw = model_selection.get("model_averaged_projected_evdf_s_per_m")
    if averaged_raw is None:
        return None
    velocity = np.asarray(velocity_grid_m_s, dtype=float)
    averaged = np.asarray(averaged_raw, dtype=float)
    if (velocity.ndim != 1 or averaged.shape != velocity.shape
            or velocity.size < 3 or not np.all(np.isfinite(velocity))
            or not np.all(np.isfinite(averaged))
            or np.any(np.diff(velocity) <= 0.0) or np.any(averaged < 0.0)):
        raise ValueError("model-averaged projected EVDF must be finite, non-negative and match the increasing velocity grid")
    normalization = float(_trapz(averaged, velocity))
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("model-averaged projected EVDF must have positive finite probability")
    if not np.isclose(normalization, 1.0, rtol=1.0e-6, atol=1.0e-8):
        raise ValueError(
            "model-averaged projected EVDF is not normalized on the declared velocity grid; "
            "candidate distributions must share a common normalized support"
        )
    reported_grid = model_selection.get("projected_evdf_velocity_grid_m_s")
    if reported_grid is not None:
        reported_grid = np.asarray(reported_grid, dtype=float)
        if reported_grid.shape != velocity.shape or not np.allclose(
            reported_grid, velocity, rtol=1.0e-10, atol=1.0e-8
        ):
            raise ValueError("model-selection EVDF grid differs from the selected inverse velocity grid")
    total_covariance = model_selection.get(
        "model_averaged_projected_evdf_covariance_s2_per_m2"
    )
    between_covariance = model_selection.get(
        "between_model_projected_evdf_covariance_s2_per_m2"
    )

    def validate_model_covariance(value, name):
        if value is None:
            return None
        matrix = np.asarray(value, dtype=float)
        if (matrix.shape != (velocity.size, velocity.size)
                or not np.all(np.isfinite(matrix))):
            raise ValueError(
                f"{name} must be finite and square on the common velocity grid"
            )
        scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
        if not np.allclose(matrix, matrix.T, rtol=1.0e-9, atol=1.0e-12 * scale):
            raise ValueError(f"{name} must be symmetric")
        matrix = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(matrix)
        eigen_scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        if float(eigenvalues.min()) < -1.0e-10 * eigen_scale:
            raise ValueError(f"{name} must be positive semidefinite")
        return matrix

    total_covariance = validate_model_covariance(
        total_covariance, "model_averaged_projected_evdf_covariance_s2_per_m2"
    )
    between_covariance = validate_model_covariance(
        between_covariance, "between_model_projected_evdf_covariance_s2_per_m2"
    )
    if total_covariance is not None and between_covariance is None:
        raise ValueError(
            "total model-averaged EVDF covariance requires its between-model component"
        )
    if total_covariance is not None:
        within_covariance = 0.5 * (
            total_covariance - between_covariance
            + (total_covariance - between_covariance).T
        )
        within_eigenvalues = np.linalg.eigvalsh(within_covariance)
        within_scale = max(
            float(np.max(np.abs(np.linalg.eigvalsh(total_covariance)))),
            float(np.max(np.abs(np.linalg.eigvalsh(between_covariance)))),
            np.finfo(float).tiny,
        )
        if float(within_eigenvalues.min()) < -1.0e-9 * within_scale:
            raise ValueError(
                "total model-averaged EVDF covariance is inconsistent with its "
                "between-model component; inferred within-model covariance is not positive semidefinite"
            )
    selected_covariance = (
        total_covariance if total_covariance is not None else between_covariance
    )
    physical_moments = _projected_evdf_physical_moments(
        velocity, averaged, selected_covariance
    )
    total_available = total_covariance is not None
    weights = model_selection.get("projected_evdf_candidate_weights")
    if isinstance(weights, dict):
        weight_values = np.asarray(list(weights.values()), dtype=float)
        if (weight_values.size == 0 or not np.all(np.isfinite(weight_values))
                or np.any(weight_values < 0.0)
                or not np.isclose(float(np.sum(weight_values)), 1.0, rtol=1.0e-8, atol=1.0e-10)):
            raise ValueError("Akaike candidate weights must be finite, non-negative and sum to one")
    return {
        "status": (
            "within_and_between_candidate_family_covariance_propagated"
            if total_available else
            "between_candidate_family_covariance_only"
            if between_covariance is not None else
            "model_averaged_moments_without_covariance"
        ),
        "model_averaged_evdf_s_per_m": averaged.copy(),
        "evdf_probability_normalization": normalization,
        "candidate_weights": weights,
        "physical_moments": physical_moments,
        "moment_covariance_scope": (
            "within_and_between_candidate_family"
            if total_available else
            "between_candidate_family_only"
            if between_covariance is not None else
            "unavailable"
        ),
        "within_model_covariance_available": total_available,
        "between_model_covariance_s2_per_m2": (
            None if between_covariance is None else np.asarray(between_covariance, dtype=float)
        ),
        "total_model_averaged_covariance_s2_per_m2": (
            None if total_covariance is None else np.asarray(total_covariance, dtype=float)
        ),
        "equations": {
            "evdf_model_average": "f_bar(v)=sum_m w_m f_m(v), with sum_m w_m=1",
            "evdf_total_covariance": "C_bar(v,v')=sum_m w_m[C_m(v,v')+(f_m(v)-f_bar(v))(f_m(v')-f_bar(v'))]",
            "physical_moment": "M_k=integral (v-u_bar)^k f_bar(v) dv",
            "moment_covariance": "C_M=J_M C_bar J_M^T, where J_M is the exact piecewise-linear EVDF moment Jacobian",
        },
        "interpretation": (
            "Physical moments are computed from the Akaike-weighted EVDF mixture. "
            "The covariance is a local delta-method propagation conditional on the "
            "candidate families, common velocity grid, likelihood and regularization; "
            "separately reported scattering-geometry and regularization-selection "
            "sensitivities are not silently folded into this matrix. Akaike weights "
            "are relative model support, not posterior probabilities."
        ),
    }


def _projected_evdf_grid_truncation_sensitivity(velocity_m_s, probability_density_s_per_m):
    """Quantify how projected-EVDF moments change when one edge cell is removed.

    This is a deterministic model-domain sensitivity diagnostic, not a
    measurement uncertainty or a confidence interval. The interior result is
    independently renormalized after removing the first and last velocity
    intervals. Piecewise-linear moments are integrated with the same exact
    quadrature as the reported EVDF moments.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    density = np.asarray(probability_density_s_per_m, dtype=float)
    if (velocity.ndim != 1 or density.shape != velocity.shape or velocity.size < 5
            or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(density))
            or np.any(np.diff(velocity) <= 0.0) or np.any(density < 0.0)):
        raise ValueError(
            "grid-truncation sensitivity requires matching finite non-negative "
            "EVDF values on an increasing grid with at least five nodes"
        )

    def _moments(v, f):
        norm_weights = _piecewise_linear_moment_weights(v, 0)
        norm = float(norm_weights @ f)
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            raise ValueError("grid-truncation sensitivity encountered a non-positive EVDF integral")
        mean_weights = _piecewise_linear_moment_weights(v, 1)
        mean = float(mean_weights @ f) / norm
        variance_weights = _piecewise_linear_moment_weights(v, 2, mean)
        third_weights = _piecewise_linear_moment_weights(v, 3, mean)
        fourth_weights = _piecewise_linear_moment_weights(v, 4, mean)
        fifth_weights = _piecewise_linear_moment_weights(v, 5, mean)
        sixth_weights = _piecewise_linear_moment_weights(v, 6, mean)
        variance = float(variance_weights @ f) / norm
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError("grid-truncation sensitivity requires positive velocity variance")
        third = float(third_weights @ f) / norm
        fourth = float(fourth_weights @ f) / norm
        fifth = float(fifth_weights @ f) / norm
        sixth = float(sixth_weights @ f) / norm
        return {
            "mean_velocity_parallel_m_s": mean,
            "velocity_parallel_variance_m2_s2": variance,
            "directional_equivalent_temperature_eV": (
                9.1093837139e-31 / 1.602176634e-19 * variance
            ),
            "central_third_velocity_moment_m3_s3": third,
            "central_fourth_velocity_moment_m4_s4": fourth,
            "central_fifth_velocity_moment_m5_s5": fifth,
            "central_sixth_velocity_moment_m6_s6": sixth,
            "skewness": third / variance**1.5,
            "excess_kurtosis": fourth / variance**2 - 3.0,
            "standardized_fifth_central_moment": fifth / variance**2.5,
            "standardized_sixth_central_moment": sixth / variance**3,
            "standardized_sixth_cumulant": (
                sixth / variance**3
                - 15.0 * fourth / variance**2
                - 10.0 * third**2 / variance**3
                + 30.0
            ),
            "excess_sixth_standardized_central_moment": sixth / variance**3 - 15.0,
        }, norm

    full, full_norm = _moments(velocity, density)
    interior, _ = _moments(velocity[1:-1], density[1:-1])
    boundary_area = 0.5 * (
        (velocity[1] - velocity[0]) * (density[0] + density[1])
        + (velocity[-1] - velocity[-2]) * (density[-2] + density[-1])
    )
    peak = float(np.max(density))
    deltas = {
        name: float(interior[name] - full[name])
        for name in full
    }
    return {
        "status": "computed_one_edge_cell_truncation_sensitivity",
        "scope": "remove_first_and_last_velocity_intervals_then_renormalize",
        "boundary_interval_probability_fraction": float(
            np.clip(boundary_area / full_norm, 0.0, 1.0)
        ),
        "boundary_interval_bounds_m_s": [
            [float(velocity[0]), float(velocity[1])],
            [float(velocity[-2]), float(velocity[-1])],
        ],
        "boundary_node_density_fraction_of_peak": (
            0.0 if peak <= 0.0 else float(max(density[0], density[-1]) / peak)
        ),
        "full_grid_moments": full,
        "interior_grid_moments": interior,
        "interior_minus_full_moments": deltas,
        "equations": {
            "edge_probability_fraction": (
                "P_edge = [integral(v0,v1,f(v)dv) + "
                "integral(vN-1,vN,f(v)dv)] / integral(v0,vN,f(v)dv)"
            ),
            "moment_domain_sensitivity": (
                "Delta M_k = M_k(v[1:-1], f[1:-1]) - M_k(v, f); "
                "each distribution is independently normalized"
            ),
        },
        "interpretation": (
            "The interior-minus-full differences quantify sensitivity to removing "
            "one measured velocity interval at each grid edge. They are not a "
            "statistical uncertainty, a tail correction, or proof that the true "
            "EVDF vanishes outside the reconstructed velocity domain."
        ),
    }


def _piecewise_linear_functional_weights(velocity_m_s, function, *, quadrature_order=24):
    """Integrate a smooth scalar functional against every piecewise-linear EVDF hat.

    The returned vector a satisfies integral(g(v) f(v) dv) ~= a @ f for
    the piecewise-linear interpolant of nodal f. Gauss-Legendre quadrature is
    applied interval-by-interval, so nonuniform velocity grids are supported.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    if (velocity.ndim != 1 or velocity.size < 2
            or not np.all(np.isfinite(velocity))
            or np.any(np.diff(velocity) <= 0.0)):
        raise ValueError("functional integration requires a finite increasing velocity grid")
    if (isinstance(quadrature_order, (bool, np.bool_))
            or not isinstance(quadrature_order, (int, np.integer))
            or quadrature_order < 2 or quadrature_order > 128):
        raise ValueError("quadrature_order must be an integer from 2 to 128")
    nodes, quadrature = np.polynomial.legendre.leggauss(int(quadrature_order))
    result = np.zeros(velocity.size, dtype=float)
    for index, (left, right) in enumerate(zip(velocity[:-1], velocity[1:])):
        half_width = 0.5 * (right - left)
        midpoint = 0.5 * (right + left)
        points = midpoint + half_width * nodes
        values = np.asarray(function(points), dtype=float)
        if values.shape != points.shape or not np.all(np.isfinite(values)):
            raise ValueError("functional integrand must return finite values matching its input")
        weighted = half_width * quadrature * values
        left_basis = (right - points) / (right - left)
        right_basis = (points - left) / (right - left)
        result[index] += float(weighted @ left_basis)
        result[index + 1] += float(weighted @ right_basis)
    return result


def _projected_evdf_relativistic_lab_moments(
    velocity_m_s, probability_density_s_per_m, covariance=None, *,
    electron_density_m3=None, electron_density_uncertainty_m3=None,
    electron_density_flux_per_density_cross_covariance_W_m2=None,
):
    """Return relativistic lab-frame moments of a projected q-parallel EVDF.

    Each observable is integrated against the piecewise-linear EVDF using
    interval-wise Gauss-Legendre quadrature. The normalized probability
    measure uses the exact trapezoidal integral of that same interpolant.
    Covariance propagation differentiates the normalized functional, including
    its normalization denominator. This is a lab-frame kinetic-energy flux,
    not the comoving 3-D heat-flux four-vector.
    """
    velocity = np.asarray(velocity_m_s, dtype=float)
    density = np.asarray(probability_density_s_per_m, dtype=float)
    c_light = 299792458.0
    electron_mass = 9.1093837139e-31
    elementary_charge = 1.602176634e-19
    if (velocity.ndim != 1 or density.shape != velocity.shape or velocity.size < 3
            or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(density))
            or np.any(np.diff(velocity) <= 0.0) or np.any(density < 0.0)):
        raise ValueError("relativistic projected moments require matching finite non-negative density and increasing velocity vectors")
    if np.any(np.abs(velocity) >= c_light):
        raise ValueError("relativistic projected EVDF velocities must satisfy |v| < c")
    intervals = np.diff(velocity)
    normalization_weights = np.empty_like(velocity)
    normalization_weights[0] = 0.5 * intervals[0]
    normalization_weights[-1] = 0.5 * intervals[-1]
    normalization_weights[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    normalization = float(normalization_weights @ density)
    if not np.isfinite(normalization) or normalization <= np.finfo(float).tiny:
        raise ValueError("relativistic projected EVDF has no positive finite probability integral")

    def kinetic_energy(v):
        beta = v / c_light
        return (1.0 / np.sqrt(1.0 - beta**2) - 1.0) * electron_mass * c_light**2

    # Integrate g(v) times the piecewise-linear EVDF, rather than applying
    # nodal trapezoids to the nonlinear relativistic energy and energy-flux
    # integrands. The same weights are used in the covariance Jacobian.
    observable_weights = np.vstack((
        _piecewise_linear_functional_weights(velocity, lambda v: v),
        _piecewise_linear_functional_weights(velocity, kinetic_energy),
        _piecewise_linear_functional_weights(velocity, lambda v: kinetic_energy(v) * v),
    ))
    means = observable_weights @ density / normalization
    covariance_out = None
    uncertainty_out = None
    if covariance is not None:
        cov = np.asarray(covariance, dtype=float)
        if cov.shape != (velocity.size, velocity.size) or not np.all(np.isfinite(cov)):
            raise ValueError("relativistic projected EVDF covariance must be finite and square on the velocity grid")
        scale = max(float(np.max(np.abs(cov))), np.finfo(float).tiny)
        if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-12 * scale):
            raise ValueError("relativistic projected EVDF covariance must be symmetric")
        eigenvalues = np.linalg.eigvalsh(cov)
        if float(eigenvalues.min()) < -1e-10 * max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny):
            raise ValueError("relativistic projected EVDF covariance must be positive semidefinite")
        jacobian = (
            observable_weights - means[:, None] * normalization_weights[None, :]
        ) / normalization
        covariance_out = jacobian @ cov @ jacobian.T
        covariance_out = 0.5 * (covariance_out + covariance_out.T)
        if not np.all(np.isfinite(covariance_out)):
            raise ValueError("relativistic projected physical-moment covariance is not finite")
        uncertainty_out = np.sqrt(np.maximum(np.diag(covariance_out), 0.0))
    if electron_density_m3 is None and electron_density_uncertainty_m3 is not None:
        raise ValueError(
            "electron_density_uncertainty_m3 requires an independently supplied electron_density_m3"
        )
    if electron_density_m3 is None and electron_density_flux_per_density_cross_covariance_W_m2 is not None:
        raise ValueError(
            "electron_density_flux_per_density_cross_covariance_W_m2 requires an independently supplied electron_density_m3"
        )
    if electron_density_uncertainty_m3 is not None and (
        isinstance(electron_density_uncertainty_m3, (bool, np.bool_))
        or not isinstance(electron_density_uncertainty_m3, (int, float, np.integer, np.floating))
        or not np.isfinite(electron_density_uncertainty_m3)
        or float(electron_density_uncertainty_m3) < 0.0
    ):
        raise ValueError("electron_density_uncertainty_m3 must be finite and non-negative")
    if electron_density_m3 is not None and (
        isinstance(electron_density_m3, (bool, np.bool_))
        or not isinstance(electron_density_m3, (int, float, np.integer, np.floating))
        or not np.isfinite(electron_density_m3)
        or float(electron_density_m3) <= 0.0
    ):
        raise ValueError("electron_density_m3 must be a positive finite scalar")
    if electron_density_flux_per_density_cross_covariance_W_m2 is not None and (
        isinstance(electron_density_flux_per_density_cross_covariance_W_m2, (bool, np.bool_))
        or not isinstance(electron_density_flux_per_density_cross_covariance_W_m2, (int, float, np.integer, np.floating))
        or not np.isfinite(electron_density_flux_per_density_cross_covariance_W_m2)
    ):
        raise ValueError(
            "electron_density_flux_per_density_cross_covariance_W_m2 must be a finite real scalar"
        )

    absolute_energy_flux = None
    absolute_energy_flux_uncertainty = None
    absolute_flux_uncertainty_assumption = "unavailable_without_evdf_covariance"
    if electron_density_m3 is not None:
        density_value = float(electron_density_m3)
        density_sigma = (
            0.0 if electron_density_uncertainty_m3 is None
            else float(electron_density_uncertainty_m3)
        )
        absolute_energy_flux = density_value * float(means[2])
        if electron_density_flux_per_density_cross_covariance_W_m2 is not None and (
            covariance_out is None or electron_density_uncertainty_m3 is None
        ):
            raise ValueError(
                "density/relativistic-flux cross-covariance requires EVDF covariance "
                "and electron_density_uncertainty_m3"
            )
        if covariance_out is not None:
            flux_per_density_variance = float(covariance_out[2, 2])
            density_variance = density_sigma**2
            cross_covariance = float(
                electron_density_flux_per_density_cross_covariance_W_m2 or 0.0
            )
            cross_limit = np.sqrt(max(density_variance * flux_per_density_variance, 0.0))
            cross_scale = max(
                cross_limit, abs(cross_covariance), np.finfo(float).tiny
            )
            if abs(cross_covariance) > cross_limit + 1e-10 * cross_scale:
                raise ValueError(
                    "density/relativistic-flux cross-covariance violates the joint PSD bound"
                )
            flux_variance = (
                density_value**2 * flux_per_density_variance
                + float(means[2])**2 * density_variance
                + 2.0 * density_value * float(means[2]) * cross_covariance
            )
            variance_scale = max(
                density_value**2 * flux_per_density_variance
                + float(means[2])**2 * density_variance
                + 2.0 * abs(density_value * float(means[2]) * cross_covariance),
                np.finfo(float).tiny,
            )
            if flux_variance < -1e-10 * variance_scale:
                raise ValueError(
                    "joint density/relativistic-flux covariance produced negative variance"
                )
            absolute_energy_flux_uncertainty = float(
                np.sqrt(max(flux_variance, 0.0))
            )
            absolute_flux_uncertainty_assumption = (
                "joint_density_evdf_flux_covariance"
                if electron_density_flux_per_density_cross_covariance_W_m2 is not None
                else "independent_density_and_evdf_flux; density treated as exact when uncertainty omitted"
                if electron_density_uncertainty_m3 is None
                else "first_order_independent_density_and_evdf_flux"
            )

    return {
        "status": "relativistic_lab_frame_moments_with_covariance" if covariance is not None else "relativistic_lab_frame_moments_only",
        "frame": "laboratory",
        "distribution_scope": "one_dimensional_q_parallel_velocity_marginal",
        "integration_method": "piecewise_linear_evdf_interval_gauss_legendre_24_point",
        "normalization_method": "exact_trapezoidal_integral_of_piecewise_linear_evdf",
        "mean_velocity_parallel_m_s": float(means[0]),
        "mean_kinetic_energy_eV": float(means[1] / elementary_charge),
        "mean_lorentz_factor": float(1.0 + means[1] / (electron_mass * c_light**2)),
        "kinetic_energy_flux_per_density_W_m": float(means[2]),
        "electron_density_input_m3": (
            None if electron_density_m3 is None else float(electron_density_m3)
        ),
        "kinetic_energy_flux_W_m2": absolute_energy_flux,
        "kinetic_energy_flux_standard_uncertainty_W_m2": absolute_energy_flux_uncertainty,
        "kinetic_energy_flux_uncertainty_assumption": absolute_flux_uncertainty_assumption,
        "moment_order": ["mean_velocity_parallel_m_s", "mean_kinetic_energy_J", "kinetic_energy_flux_per_density_W_m"],
        "moment_covariance": covariance_out,
        "moment_standard_uncertainty": (
            None if uncertainty_out is None else {
                "mean_velocity_parallel_m_s": float(uncertainty_out[0]),
                "mean_kinetic_energy_J": float(uncertainty_out[1]),
                "mean_kinetic_energy_eV": float(uncertainty_out[1] / elementary_charge),
                "mean_lorentz_factor": float(
                    uncertainty_out[1] / (electron_mass * c_light**2)
                ),
                "kinetic_energy_flux_per_density_W_m": float(uncertainty_out[2]),
            }
        ),
        "equations": {
            "lorentz_factor": "gamma(v)=1/sqrt(1-v^2/c^2)",
            "kinetic_energy": "E_k(v)=(gamma(v)-1)*m_e*c^2",
            "mean_kinetic_energy": "<E_k>=integral(E_k(v)*f_q(v)dv)",
            "lab_frame_energy_flux_per_density": "F_E,q/n_e=integral(E_k(v)*v*f_q(v)dv)",
            "normalized_moment_jacobian": "d<M>/df_i=[a_i-<M>*w_i]/(w.f), where a_i=integral(g(v)*phi_i(v)dv) and w_i=integral(phi_i(v)dv)",
        },
        "kinetic_energy_definition": "E_k=(gamma-1)*m_e*c^2; gamma=(1-v_parallel^2/c^2)^(-1/2)",
        "flux_definition": "n_e*integral(E_k*v_parallel*f_q(v_parallel)dv_parallel); absolute flux requires independent n_e",
        "heat_flux_status": "not_inferred_from_single_projected_marginal",
        "limitations": [
            "This is the exact relativistic laboratory-frame kinetic-energy flux of the measured q-parallel marginal, not the comoving heat flux.",
            "A single projected marginal does not identify perpendicular energy, the full 3-D EVDF, or the relativistic heat-flux four-vector.",
        ],
    }


def infer_projected_parallel_heat_flux(
    velocity_m_s,
    probability_density_s_per_m,
    covariance=None,
    *,
    electron_density_m3=None,
    electron_density_uncertainty_m3=None,
    electron_density_mu3_cross_covariance_s_minus3=None,
):
    """Compute the identifiable 1-D projected parallel kinetic-energy flux.

    The absolute flux is returned only when an independent density is
    supplied. This function intentionally does not label the result as the
    complete 3-D electron heat flux.
    """
    moments = _projected_evdf_physical_moments(
        velocity_m_s,
        probability_density_s_per_m,
        covariance,
        electron_density_m3=electron_density_m3,
        electron_density_uncertainty_m3=electron_density_uncertainty_m3,
        electron_density_mu3_cross_covariance_s_minus3=(
            electron_density_mu3_cross_covariance_s_minus3
        ),
    )
    return {
        "parallel_projected_heat_flux_per_density_W_m": moments[
            "parallel_projected_heat_flux_per_density_W_m"
        ],
        "parallel_projected_heat_flux_W_m2": moments[
            "parallel_projected_heat_flux_W_m2"
        ],
        "parallel_projected_heat_flux_standard_uncertainty_W_m2": moments[
            "parallel_projected_heat_flux_standard_uncertainty_W_m2"
        ],
        "heat_flux_physical_scope": moments["heat_flux_physical_scope"],
    }


def _apply_response_matrix(response, spectrum, wavelength_nm):
    """Apply a bin-probability response while conserving integrated spectral power."""
    axis = np.asarray(wavelength_nm, dtype=float)
    values = np.asarray(spectrum, dtype=float)
    matrix = np.asarray(response, dtype=float)
    if values.shape != axis.shape or matrix.shape != (axis.size, axis.size):
        raise ValueError("response matrix, spectrum and wavelength axis must share a square grid")
    widths = _wavelength_bin_widths(axis)
    return (matrix @ (values*widths))/widths


def _moment_statistics(
    x, y, background_fraction, background_mask, background_signal=None,
):
    if background_signal is not None:
        background = np.asarray(background_signal, dtype=float)
        if background.shape != x.shape or not np.all(np.isfinite(background)):
            raise ValueError("background_signal must be a finite array matching wavelength_nm")
        background_source = "explicit_fitted_background_signal"
    else:
        if background_mask is None:
            if background_fraction is None:
                raise ValueError("Specify background_signal, background_mask, or an explicit background_fraction; no spectral-edge background is assumed.")
            edge_width = float(background_fraction) * float(x[-1] - x[0])
            mask = (x <= x[0] + edge_width) | (x >= x[-1] - edge_width)
            background_source = "spectral_edges_assumed_background_by_wavelength_span"
        else:
            mask = background_mask
            background_source = "user_supplied_background_mask"
        minimum_background_samples = 2 if background_mask is None else 3
        if np.count_nonzero(mask) < minimum_background_samples:
            raise ValueError(f"background selection must include at least {minimum_background_samples} wavelength samples")
        slope, intercept = np.polyfit(x[mask], y[mask], 1)
        background = slope * x + intercept
    corrected = y - background
    positive = np.maximum(corrected, 0.0)
    negative = np.minimum(corrected, 0.0)
    # Use one finite-volume wavelength-bin measure consistently for areas
    # and all moments. Mixing trapezoidal areas with midpoint-bin moments
    # biases non-uniform calibrated wavelength grids.
    quadrature = _wavelength_bin_widths(x)
    positive_area = float(np.sum(positive * quadrature))
    negative_area = float(np.sum(negative * quadrature))
    signed_area = float(np.sum(corrected * quadrature))
    signal_scale = float(np.max(np.abs(y)))
    area_tolerance = 100.0 * np.finfo(float).eps * signal_scale * float(np.sum(quadrature))
    if not np.isfinite(signed_area) or signed_area <= area_tolerance:
        raise ValueError("No positive spectral area (signed integral) remains after background subtraction")
    measure = corrected * quadrature
    measure_sum = float(np.sum(measure))
    normalized = measure / measure_sum
    center = float(np.sum(normalized * x))
    centered = x - center
    variance = float(np.sum(normalized * centered**2))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Signed spectral measure has non-positive observed variance; inspect background selection and signal uncertainty")
    sigma_observed = float(np.sqrt(variance))
    skewness = float(np.sum(normalized * centered**3) / variance**1.5)
    kurtosis = float(np.sum(normalized * centered**4) / variance**2 - 3.0)
    total_absolute = positive_area + abs(negative_area)
    negative_fraction = abs(negative_area) / total_absolute if total_absolute > 0 else 0.0
    return {
        "background": background, "corrected": corrected, "positive": positive,
        "negative_area": negative_area, "positive_area": positive_area,
        "signed_area": signed_area, "quadrature": quadrature, "measure": measure,
        "center": center, "variance": variance, "sigma_observed": sigma_observed,
        "skewness": skewness,
        "kurtosis": kurtosis, "negative_fraction": negative_fraction,
        "background_source": background_source,
    }


def analyze_thomson_spectral_distribution(
    wavelength_nm,
    signal,
    *,
    instrument_response_matrix=None,
    signal_uncertainty=None,
    signal_covariance=None,
    background_fraction: float | None = None,
    background_mask=None,
    background_signal=None,
    background_signal_uncertainty=None,
    background_signal_covariance=None,
    signal_background_cross_covariance=None,
    moment_mc_samples: int = 200,
    physical_model: str | None = None,
    physical_initial=None,
    incident_polarization=None,
    include_compton_recoil: bool | None = None,
    physical_background_model: str | None = None,
    model_discrepancy_covariance=None,
    systematic_covariance=None,
    laser_wavelength_nm: float | None = None,
    scattering_angle_rad: float | None = None,
    laser_wavelength_uncertainty_nm: float | None = None,
    scattering_angle_uncertainty_rad: float | None = None,
    laser_angle_covariance_nm_rad: float = 0.0,
    fit_geometry_cross_covariance_nm2_rad: np.ndarray | None = None,
    physical_fit_options: dict | None = None,
    radius_m: float | None = None,
    projected_evdf_options: dict | None = None,
) -> dict:
    """Characterize the measured, calibrated Thomson spectrum without refitting physics.

    This subanalysis reports observed wavelength-space moments and a Gaussian
    shape fit. Physical plasma parameters are extracted by the canonical Analysis 1
    forward model from the same measured spectrum; they are not accepted here as
    externally supplied inputs. The measured response matrix is used only as a
    forward operator in the shape fit; the measured spectrum is never deconvolved
    or otherwise corrected. Signed background-subtracted samples, including
    negative noise residuals, are retained for moment calculations.
    """
    x = _vector(wavelength_nm, "wavelength_nm")
    y = _vector(signal, "signal")
    if x.size != y.size:
        raise ValueError("wavelength_nm and signal must have equal lengths")
    if np.any(np.diff(x) <= 0):
        raise ValueError("wavelength_nm must be strictly increasing")
    if instrument_response_matrix is None:
        raise ValueError("A measured instrument_response_matrix is required for the forward shape fit; no scalar-width correction is supported.")
    if background_fraction is not None and (isinstance(background_fraction, (bool, np.bool_)) or not isinstance(background_fraction, (int, float, np.integer, np.floating)) or not np.isfinite(background_fraction) or not (0.0 < background_fraction < 0.5)):
        raise ValueError("background_fraction must be None or an explicitly selected finite real number strictly between 0 and 0.5")
    if isinstance(moment_mc_samples, (bool, np.bool_)) or not isinstance(moment_mc_samples, (int, np.integer)) or moment_mc_samples < 20:
        raise ValueError("moment_mc_samples must be an integer >= 20")

    response = None
    if instrument_response_matrix is not None:
        raw_response = np.asarray(instrument_response_matrix)
        if raw_response.dtype.kind not in "iuf":
            raise ValueError("instrument_response_matrix must contain real numeric values, not booleans, strings or complex values")
        response = raw_response.astype(float, copy=False)
        if response.shape != (x.size, x.size) or not np.all(np.isfinite(response)) or np.any(response < 0):
            raise ValueError("instrument_response_matrix must be a finite non-negative square matrix on the wavelength grid")
        column_sums = np.sum(response, axis=0)
        if np.any(column_sums <= 0):
            raise ValueError("instrument_response_matrix must have positive column sums")
        if not np.allclose(column_sums, 1.0, rtol=1e-8, atol=1e-10):
            raise ValueError(
                "measured instrument_response_matrix columns must already sum to one; "
                "the calibrated response operator is not renormalized"
            )

    mask = None
    if background_mask is not None:
        raw_mask = np.asarray(background_mask)
        if raw_mask.dtype.kind != "b" or raw_mask.shape != x.shape:
            raise ValueError("background_mask must be a boolean array matching wavelength_nm")
        if np.count_nonzero(raw_mask) < 3:
            raise ValueError("background_mask must select at least three samples")
        mask = raw_mask.astype(bool, copy=True)
    explicit_background = None
    if background_signal is not None:
        explicit_background = _vector(background_signal, "background_signal")
        if explicit_background.size != x.size:
            raise ValueError("background_signal must have the same length as wavelength_nm")

    if background_signal_uncertainty is not None and background_signal_covariance is not None:
        raise ValueError("Supply background_signal_uncertainty or background_signal_covariance, not both.")
    background_uncertainty = None
    background_covariance_matrix = None
    background_covariance_cholesky = None
    if background_signal_uncertainty is not None or background_signal_covariance is not None:
        if explicit_background is None:
            raise ValueError("Background uncertainty is supported only with an explicitly supplied background_signal; mask/fraction backgrounds are refitted within each signal draw.")
        if background_signal_uncertainty is not None:
            background_uncertainty = _vector(background_signal_uncertainty, "background_signal_uncertainty")
            if background_uncertainty.size != x.size or np.any(background_uncertainty <= 0.0):
                raise ValueError("background_signal_uncertainty must be strictly positive and match wavelength_nm")
        else:
            raw_background_covariance = np.asarray(background_signal_covariance)
            if raw_background_covariance.dtype.kind not in "iuf":
                raise ValueError("background_signal_covariance must contain real numeric values")
            background_covariance_matrix = raw_background_covariance.astype(float, copy=False)
            if background_covariance_matrix.shape != (x.size, x.size) or not np.all(np.isfinite(background_covariance_matrix)):
                raise ValueError("background_signal_covariance must be a finite square matrix matching wavelength_nm")
            if not np.allclose(background_covariance_matrix, background_covariance_matrix.T, rtol=1e-10, atol=0.0):
                raise ValueError("background_signal_covariance must be symmetric")
            try:
                background_covariance_cholesky = np.linalg.cholesky(background_covariance_matrix)
            except np.linalg.LinAlgError as exc:
                raise ValueError("background_signal_covariance must be positive definite") from exc

    background_selection_count = sum(
        value is not None for value in (explicit_background, mask, background_fraction)
    )
    if background_selection_count == 0:
        raise ValueError(
            "Background is not inferred automatically. Supply background_signal, "
            "background_mask, or explicitly select background_fraction."
        )
    if background_selection_count > 1:
        raise ValueError(
            "Supply exactly one background specification: background_signal, "
            "background_mask, or background_fraction."
        )

    uncertainty = None
    signal_covariance_matrix = None
    covariance_cholesky = None
    if signal_uncertainty is not None and signal_covariance is not None:
        raise ValueError("Supply signal_uncertainty or signal_covariance, not both.")
    if signal_uncertainty is not None:
        uncertainty = _vector(signal_uncertainty, "signal_uncertainty")
        if uncertainty.size != y.size:
            raise ValueError("signal_uncertainty must have the same length as signal")
        if np.any(uncertainty <= 0):
            raise ValueError("signal_uncertainty must be strictly positive")
    if signal_covariance is not None:
        covariance_raw = np.asarray(signal_covariance)
        if covariance_raw.dtype.kind not in "iuf":
            raise ValueError("signal_covariance must contain real numeric values")
        signal_covariance_matrix = covariance_raw.astype(float, copy=False)
        if signal_covariance_matrix.shape != (y.size, y.size) or not np.all(np.isfinite(signal_covariance_matrix)):
            raise ValueError("signal_covariance must be a finite square matrix matching signal")
        if not np.allclose(signal_covariance_matrix, signal_covariance_matrix.T, rtol=1e-10, atol=0.0):
            raise ValueError("signal_covariance must be symmetric")
        try:
            covariance_cholesky = np.linalg.cholesky(signal_covariance_matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError("signal_covariance must be positive definite") from exc

    # Model discrepancy and systematic calibration errors are additive
    # spectral covariance components. Keep them distinct in the reported
    # contract, but include both in moment uncertainty propagation.
    def _positive_semidefinite_covariance(value, name):
        if value is None:
            return None, None
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numeric values")
        matrix = raw.astype(float, copy=False)
        if matrix.shape != (x.size, x.size) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} must be a finite square matrix matching wavelength_nm")
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14):
            raise ValueError(f"{name} must be symmetric")
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
        scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        if float(np.min(eigenvalues)) < -1e-10 * scale:
            raise ValueError(f"{name} must be positive semidefinite")
        eigenvalues = np.maximum(eigenvalues, 0.0)
        factor = eigenvectors * np.sqrt(eigenvalues)[None, :]
        return matrix.copy(), factor

    model_discrepancy_matrix, model_discrepancy_factor = _positive_semidefinite_covariance(
        model_discrepancy_covariance, "model_discrepancy_covariance"
    )
    systematic_matrix, systematic_factor = _positive_semidefinite_covariance(
        systematic_covariance, "systematic_covariance"
    )

    joint_signal_background_cholesky = None
    if signal_background_cross_covariance is not None:
        if explicit_background is None:
            raise ValueError(
                "signal_background_cross_covariance requires an explicitly supplied background_signal."
            )
        if signal_covariance_matrix is None and uncertainty is None:
            raise ValueError(
                "signal_background_cross_covariance requires signal_uncertainty or signal_covariance."
            )
        if background_covariance_matrix is None and background_uncertainty is None:
            raise ValueError(
                "signal_background_cross_covariance requires background_signal_uncertainty or background_signal_covariance."
            )
        raw_cross_covariance = np.asarray(signal_background_cross_covariance)
        if raw_cross_covariance.dtype.kind not in "iuf":
            raise ValueError("signal_background_cross_covariance must contain real numeric values")
        cross_covariance = raw_cross_covariance.astype(float, copy=False)
        if cross_covariance.shape != (x.size, x.size) or not np.all(np.isfinite(cross_covariance)):
            raise ValueError(
                "signal_background_cross_covariance must be a finite square wavelength-space matrix."
            )
        signal_covariance_for_joint = (
            signal_covariance_matrix if signal_covariance_matrix is not None
            else np.diag(uncertainty**2)
        )
        background_covariance_for_joint = (
            background_covariance_matrix if background_covariance_matrix is not None
            else np.diag(background_uncertainty**2)
        )
        joint_covariance = np.block([
            [signal_covariance_for_joint, cross_covariance],
            [cross_covariance.T, background_covariance_for_joint],
        ])
        joint_covariance = 0.5 * (joint_covariance + joint_covariance.T)
        try:
            joint_signal_background_cholesky = np.linalg.cholesky(joint_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "The joint signal/background covariance, including signal_background_cross_covariance, must be positive definite."
            ) from exc

    moments = _moment_statistics(x, y, background_fraction, mask, explicit_background)
    background = moments["background"]
    corrected = moments["corrected"]
    weights = moments["positive"]
    area = moments["positive_area"]
    negative_area = moments["negative_area"]
    center = moments["center"]
    variance_observed = moments["variance"]
    sigma_observed = moments["sigma_observed"]
    skewness = moments["skewness"]
    excess_kurtosis = moments["kurtosis"]
    quadrature = moments["quadrature"]
    spectral_measure = moments["measure"]

    peak = int(np.argmax(corrected))
    amplitude0 = float(max(corrected[peak], np.finfo(float).tiny))
    spacing = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    if explicit_background is not None:
        initial_background_slope = float(np.polyfit(x, background, 1)[0])
    elif mask is not None:
        initial_background_slope = float(np.polyfit(x[mask], y[mask], 1)[0])
    else:
        edge_count = max(3, int(np.ceil(x.size * background_fraction)))
        edge_indices = np.r_[np.arange(edge_count), np.arange(x.size-edge_count, x.size)]
        initial_background_slope = float(np.polyfit(
            x[edge_indices], y[edge_indices], 1
        )[0])
    p0 = [
        amplitude0, float(x[peak]), max(sigma_observed, spacing),
        float(np.interp(x[peak], x, background)), initial_background_slope,
    ]
    lower = [0.0, float(x[0]), max(spacing * 0.25, np.finfo(float).eps), -np.inf, -np.inf]
    upper = [np.inf, float(x[-1]), span, np.inf, np.inf]
    fit_scale = float(np.max(np.abs(y)))
    if fit_scale <= 0:
        raise ValueError("Signal must have nonzero scale for Gaussian fitting")
    fit_y = y / fit_scale
    # Include additive model-discrepancy and systematic spectral errors in
    # the likelihood itself, rather than only inflating moment error bars.
    # Independent components obey C_fit = C_measurement + C_model + C_systematic.
    fit_covariance_components = []
    if uncertainty is not None:
        fit_covariance_components.append(np.diag(uncertainty**2))
    elif signal_covariance_matrix is not None:
        fit_covariance_components.append(signal_covariance_matrix)
    if model_discrepancy_matrix is not None:
        fit_covariance_components.append(model_discrepancy_matrix)
    if systematic_matrix is not None:
        fit_covariance_components.append(systematic_matrix)
    fit_total_covariance = None
    fit_total_covariance_cholesky = None
    if fit_covariance_components:
        fit_total_covariance = np.sum(fit_covariance_components, axis=0)
        fit_total_covariance = 0.5 * (fit_total_covariance + fit_total_covariance.T)
        try:
            fit_total_covariance_cholesky = np.linalg.cholesky(fit_total_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "The combined measurement, model-discrepancy and systematic "
                "spectral covariance used by the Gaussian fit must be positive definite."
            ) from exc
    fit_sigma = (
        fit_total_covariance / fit_scale**2
        if fit_total_covariance is not None else None
    )
    fit_p0 = [p0[0] / fit_scale, p0[1], p0[2], p0[3] / fit_scale, p0[4] / fit_scale]
    fit_lower = [lower[0] / fit_scale, lower[1], lower[2], lower[3], lower[4] / fit_scale]
    fit_upper = [upper[0] / fit_scale, upper[1], upper[2], upper[3], upper[4] / fit_scale]

    if response is None:
        fit_model = _gaussian_background
    else:
        def fit_model(wavelength, amplitude, fitted_center, sigma, intercept, slope):
            intrinsic = amplitude * np.exp(-0.5 * ((wavelength - fitted_center) / sigma) ** 2)
            convolved = _apply_response_matrix(response, intrinsic, x)
            return convolved + intercept + slope * (wavelength - fitted_center)

    try:
        scaled_params, scaled_covariance = curve_fit(
            fit_model, x, fit_y, p0=fit_p0, bounds=(fit_lower, fit_upper),
            sigma=fit_sigma, absolute_sigma=(fit_total_covariance is not None), maxfev=50000,
        )
        # fit_model is evaluated in normalized-intensity space. Keep the
        # optimizer parameters for model evaluation and expose the converted
        # measured-unit parameters/covariance separately.
        parameter_scales = np.array([fit_scale, 1.0, 1.0, fit_scale, fit_scale])
        params = scaled_params * parameter_scales
        covariance = scaled_covariance * np.outer(parameter_scales, parameter_scales)
        fitted = fit_scale * fit_model(x, *scaled_params)
    except (ValueError, RuntimeError, FloatingPointError, OverflowError) as exc:
        raise ValueError(f"Gaussian spectral-shape fit failed: {exc}") from exc
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(fitted)):
        raise ValueError("Gaussian spectral-shape fit returned non-finite results")
    residual = y - fitted
    dof = max(1, x.size - len(params))
    if fit_total_covariance_cholesky is not None:
        whitened_residual = np.linalg.solve(fit_total_covariance_cholesky, residual)
        chi_square_raw = float(whitened_residual @ whitened_residual)
    else:
        chi_square_raw = None
    chi_square = chi_square_raw if chi_square_raw is not None and np.isfinite(chi_square_raw) else None
    reduced_chi_square = None if chi_square is None else float(chi_square / dof)
    ss_total = float(np.sum((y - np.mean(y))**2))
    r_squared = float(1.0 - np.sum(residual**2) / ss_total) if ss_total > 0 else None
    parameter_uncertainties = [float(np.sqrt(max(float(v),0.0))) if np.isfinite(v) else None for v in np.diag(covariance)]

    moment_uncertainties = {}
    successful_draws = 0
    moment_covariance_order = None
    moment_covariance_matrix = None
    moment_correlation_matrix = None
    if (uncertainty is not None or signal_covariance_matrix is not None
            or background_uncertainty is not None or background_covariance_matrix is not None
            or model_discrepancy_factor is not None or systematic_factor is not None):
        rng = np.random.default_rng(58123)
        draws = []
        for _ in range(int(moment_mc_samples)):
            sampled_background = explicit_background
            if joint_signal_background_cholesky is not None:
                joint_noise = joint_signal_background_cholesky @ rng.normal(size=2 * x.size)
                sampled_signal = y + joint_noise[:x.size]
                sampled_background = explicit_background + joint_noise[x.size:]
            else:
                sampled_signal = (
                    y + rng.normal(0.0, uncertainty)
                    if uncertainty is not None else
                    y + covariance_cholesky @ rng.normal(size=y.size)
                    if signal_covariance_matrix is not None else y.copy()
                )
                if background_uncertainty is not None:
                    sampled_background = explicit_background + rng.normal(0.0, background_uncertainty)
                elif background_covariance_matrix is not None:
                    sampled_background = explicit_background + background_covariance_cholesky @ rng.normal(size=x.size)
            # Independent additive discrepancy and calibration components:
            # C_total = C_measurement + C_model + C_systematic. Correlations
            # within each component are retained by its matrix square root.
            if model_discrepancy_factor is not None:
                sampled_signal = sampled_signal + model_discrepancy_factor @ rng.normal(size=x.size)
            if systematic_factor is not None:
                sampled_signal = sampled_signal + systematic_factor @ rng.normal(size=x.size)
            try:
                sample = _moment_statistics(x, sampled_signal, background_fraction, mask, sampled_background)
                draws.append(sample)
            except ValueError:
                continue
        successful_draws = len(draws)
        minimum_draws = max(20, int(np.ceil(0.8 * moment_mc_samples)))
        if successful_draws >= minimum_draws:
            for key, out_key in (
                ("center", "spectral_centroid_uncertainty_nm"),
                ("variance", "observed_variance_uncertainty_nm2"),
                ("sigma_observed", "observed_sigma_uncertainty_nm"),
                ("skewness", "spectral_skewness_uncertainty"),
                ("kurtosis", "spectral_excess_kurtosis_uncertainty"),
            ):
                moment_uncertainties[out_key] = float(np.std([item[key] for item in draws], ddof=1))
            # Keep nonlinear cross-moment dependence; marginal 1-sigma values
            # alone are insufficient for downstream joint inference.
            moment_covariance_order = (
                "spectral_centroid_nm", "observed_variance_nm2",
                "observed_sigma_nm", "spectral_skewness",
                "spectral_excess_kurtosis",
            )
            draw_matrix = np.asarray([
                [item[key] for key in ("center", "variance", "sigma_observed", "skewness", "kurtosis")]
                for item in draws
            ], dtype=float)
            moment_covariance_matrix = np.atleast_2d(np.cov(draw_matrix, rowvar=False, ddof=1))
            moment_covariance_matrix = 0.5 * (moment_covariance_matrix + moment_covariance_matrix.T)
            covariance_scale = max(float(np.max(np.abs(moment_covariance_matrix))), np.finfo(float).tiny)
            if (not np.all(np.isfinite(moment_covariance_matrix))
                    or float(np.linalg.eigvalsh(moment_covariance_matrix)[0]) < -1e-10 * covariance_scale):
                raise ValueError("Monte Carlo spectral-moment covariance is not positive semidefinite")
            moment_sd = np.sqrt(np.maximum(np.diag(moment_covariance_matrix), 0.0))
            moment_correlation_matrix = np.divide(
                moment_covariance_matrix, np.outer(moment_sd, moment_sd),
                out=np.zeros_like(moment_covariance_matrix),
                where=np.outer(moment_sd, moment_sd) > 0.0,
            )
        else:
            moment_covariance_order = None
            moment_covariance_matrix = None
            moment_correlation_matrix = None
            moment_uncertainties["moment_uncertainty_warning"] = "Too few valid signal/background Monte Carlo draws to estimate moment uncertainty."
    covariance_valid = bool(np.all(np.isfinite(covariance)) and np.all(np.diag(covariance) > 0))
    covariance_condition = None
    if covariance_valid:
        scale = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(scale, scale)
        covariance_condition = float(np.linalg.cond(correlation))
        covariance_valid = bool(np.isfinite(covariance_condition) and covariance_condition <= 1e14)
    result = {
        "wavelength_nm": x.copy(), "signal": y.copy(), "background": background,
        "background_subtracted_signal": corrected,
        "positive_spectral_weights": weights,
        "wavelength_quadrature_weights_nm": quadrature,
        "integrated_spectral_measure": spectral_measure,
        "integrated_positive_spectral_signal": area,
        "integrated_signed_spectral_signal": float(moments["signed_area"]),
        "integrated_negative_background_subtracted_signal": negative_area,
        "negative_area_fraction": float(moments["negative_fraction"]),
        "negative_area_fraction_removed_by_clipping": 0.0,
        "moment_weighting_method": "signed_background_subtracted_spectral_measure",
        "moment_clipping_bias_warning": "No clipping is applied; signed moments require positive integrated area and variance and remain sensitive to the supplied background model.",
        "background_estimation_method": moments["background_source"],
        "background_identifiability_status": (
            "researcher_supplied_background"
            if explicit_background is not None or mask is not None
            else "edge_fraction_assumption_not_independently_identified"
        ),
        "background_confidence_note": (
            "Supplied background uncertainty is propagated with the supplied signal/background cross-covariance when present; otherwise signal and background errors are treated as independent. Possible signal contamination is not independently identified."
            if background_uncertainty is not None or background_covariance_matrix is not None
            else "The supplied background is treated as fixed; its uncertainty and possible signal contamination are not independently identified by this subanalysis."
        ),
        "background_uncertainty_model": (
            "independent_pointwise_background_signal_uncertainty" if background_uncertainty is not None else
            "joint_signal_background_covariance" if joint_signal_background_cholesky is not None else
            "independent_full_background_signal_covariance" if background_covariance_matrix is not None else
            "fixed_background_no_background_uncertainty_supplied"
        ),
        "background_uncertainty_supplied": bool(background_uncertainty is not None or background_covariance_matrix is not None),
        "background_mask": mask,
        "spectral_centroid_nm": center,
        "observed_sigma_nm": sigma_observed,
        "gaussian_width_interpretation": "Observed wavelength-space shape descriptor only; it is not a unique electron temperature or an EVDF width.",
        "gaussian_width_is_physical_temperature": False,
        "physical_temperature_source": "The separately selected canonical Thomson physical forward-model fit to the calibrated measured spectrum; not this Gaussian shape fit.",
        "observed_variance_nm2": variance_observed,
        "instrument_response_model": "measured_response_matrix_used_in_forward_shape_fit",
        "gaussian_fit_uncertainty_scope": "conditional_on_fixed_supplied_measured_response_matrix",
        "spectral_skewness": float(skewness),
        "spectral_excess_kurtosis": float(excess_kurtosis),
        **moment_uncertainties,
        "spectral_moment_covariance_order": moment_covariance_order if moment_covariance_matrix is not None else None,
        "spectral_moment_covariance": moment_covariance_matrix,
        "spectral_moment_correlation": moment_correlation_matrix,
        "spectral_moment_covariance_scope": (
            "joint Monte Carlo covariance of signed wavelength-space centroid, variance, standard deviation, skewness and excess kurtosis; includes all supplied measurement/background/cross/model/systematic covariance components"
            if moment_covariance_matrix is not None
            else "unavailable_due_to_insufficient_valid_monte_carlo_draws_or_no_uncertainty_inputs"
        ),
        "moment_uncertainty_method": (
            "parametric Monte Carlo from the correlated joint signal/background block covariance plus independent model-discrepancy/systematic components"
            if joint_signal_background_cholesky is not None and (
                model_discrepancy_factor is not None or systematic_factor is not None
            ) else
            "parametric Monte Carlo from the correlated joint signal/background block covariance"
            if joint_signal_background_cholesky is not None else
            "parametric Monte Carlo from supplied measurement, background, model-discrepancy and systematic covariance components"
            if (
                signal_covariance_matrix is not None or uncertainty is not None
                or background_uncertainty is not None or background_covariance_matrix is not None
                or model_discrepancy_factor is not None or systematic_factor is not None
            ) else "not_available"
        ),
        "signal_uncertainty_model": (
            "full_within_channel_spectral_covariance"
            if signal_covariance_matrix is not None else
            "independent_pointwise_standard_uncertainties"
            if uncertainty is not None else
            "not_supplied"
        ),
        "moment_uncertainty_successful_draws": int(successful_draws),
        "moment_uncertainty_covariance_components": {
            "measurement_covariance_included": bool(
                uncertainty is not None or signal_covariance_matrix is not None
            ),
            "background_covariance_included": bool(
                background_uncertainty is not None or background_covariance_matrix is not None
            ),
            "model_discrepancy_covariance_included": model_discrepancy_matrix is not None,
            "systematic_covariance_included": systematic_matrix is not None,
            "components_assumed_mutually_independent": True,
            "sampling_method": "independent_multivariate_gaussian_components_within_component_correlations_preserved",
        },
        "gaussian_fit_parameters": {
            "amplitude": float(params[0]), "center_nm": float(params[1]),
            "sigma_nm": float(params[2]), "background_intercept": float(params[3]),
            "background_slope_per_nm": float(params[4]),
        },
        "gaussian_fit_parameter_uncertainties": {
            "amplitude": parameter_uncertainties[0], "center_nm": parameter_uncertainties[1],
            "sigma_nm": parameter_uncertainties[2], "background_intercept": parameter_uncertainties[3],
            "background_slope_per_nm": parameter_uncertainties[4],
        },
        "gaussian_fit_covariance_valid": covariance_valid,
        "gaussian_fit_likelihood_covariance_components": {
            "measurement_included": bool(uncertainty is not None or signal_covariance_matrix is not None),
            "model_discrepancy_included": model_discrepancy_matrix is not None,
            "systematic_included": systematic_matrix is not None,
            "independence_assumption_between_components": "additive_independent_covariance_components",
            "covariance_definition": "C_fit=C_measurement+C_model_discrepancy+C_systematic",
            "used_in_optimizer_and_chi_square": fit_total_covariance is not None,
        },
        "gaussian_fit_statistical_weighting_status": (
            "weighted_by_measurement_plus_model_discrepancy_plus_systematic_covariance"
            if fit_total_covariance is not None and (model_discrepancy_matrix is not None or systematic_matrix is not None) else
            "weighted_by_full_within_channel_spectral_covariance"
            if signal_covariance_matrix is not None else
            "weighted_by_independent_pointwise_measurement_uncertainty"
            if uncertainty is not None else
            "unweighted_least_squares_no_measurement_uncertainty_supplied"
        ),
        "gaussian_fit_covariance_interpretation": (
            "conditional_local_covariance_for_fixed_background_and_fixed_measured_response_with_all_supplied_spectral_covariance_components"
            if fit_total_covariance is not None and (model_discrepancy_matrix is not None or systematic_matrix is not None) else
            "conditional_local_covariance_for_fixed_background_and_fixed_measured_response"
            if fit_total_covariance is not None else
            "residual_variance_scaled_local_covariance_not_measurement_noise_calibrated"
        ),
        "moment_interpretation": (
            "Moments use signed background-subtracted spectral measure; negative residuals are retained, not clipped. They describe the measured wavelength distribution and are not an electron velocity distribution."
        ),
        "gaussian_fit_covariance_correlation_condition_number": covariance_condition,
        "fitted_spectrum": fitted, "residual": residual,
        "degrees_of_freedom": int(dof), "chi_square": chi_square,
        "reduced_chi_square": reduced_chi_square, "r_squared": r_squared,
        "model": "observed Thomson spectral moments and response-convolved Gaussian shape diagnostics",
        "parameter_identifiability": spectral_distribution_identifiability(),
        "assumptions": [
            "Calibrated, strictly increasing wavelength axis",
            "A measured instrument-response matrix is used only in the forward shape fit; measured input data are not corrected",
            "Background moments use an explicitly supplied fitted background, a user mask, or spectral-edge estimation in that order",
            "Signed background-subtracted signal is used for moments without clipping negative residuals",
        ],
        "limitations": [
            "Spectral moments characterize measured wavelength distribution and are not a unique electron velocity distribution",
            "Signed moments can become unstable when the background-subtracted integrated area is small or the variance is non-positive",
            "No instrument-width deconvolution or correction of the measured spectrum is performed",
            "The edge-background fallback can remove real signal if the physical spectrum extends into both edges; supply background_mask to identify background-only samples",
            "Physical plasma parameters are extracted separately by the canonical Analysis 1 forward fit from the same calibrated measured spectrum; moments are not used as a surrogate electron velocity distribution",
            "Pointwise-noise Monte Carlo treats wavelength samples as independent; supplied full within-channel covariance is sampled jointly. Signal/background cross-covariance is sampled jointly when supplied as a positive-definite block covariance; without it, the two are treated as independent. Possible signal contamination in the supplied background remains non-identifiable.",
        ],
    }

    # Accept the canonical Analysis-1 model identifiers as well as the
    # historical short names used by the spectral-distribution UI. Resolve
    # aliases only at the solver boundary; preserve the caller's selected
    # identifier in the public result.
    supported_physical_models = {
        "non_collective_maxwellian",
        "non_collective_kappa", "kappa",
        "non_collective_relativistic_maxwell_juttner", "relativistic_maxwell_juttner",
        "collective_maxwellian", "collective_kappa",
    }
    kinetic_model_aliases = {
        "non_collective_kappa": "kappa",
        "non_collective_relativistic_maxwell_juttner": "relativistic_maxwell_juttner",
    }
    kinetic_solver_model = kinetic_model_aliases.get(physical_model, physical_model)
    if physical_model is not None and physical_model not in supported_physical_models:
        raise ValueError(
            "physical_model must be one of: "
            + ", ".join(sorted(supported_physical_models))
        )
    if physical_fit_options is not None and physical_model is None:
        raise ValueError(
            "physical_fit_options requires an explicitly selected physical_model"
        )
    if physical_model is None and any(value is not None for value in (
        physical_initial, incident_polarization, include_compton_recoil,
        physical_background_model,
    )):
        raise ValueError("physical inference controls require an explicitly selected physical_model")
    # Additive discrepancy/systematic covariance is also a first-class input
    # to the projected-EVDF inverse. Do not incorrectly classify those
    # covariance components as physical-fit controls when no parametric model
    # was selected; the EVDF-only path consumes them below.
    if physical_model is None and projected_evdf_options is None and any(
        value is not None for value in (
            laser_wavelength_uncertainty_nm, scattering_angle_uncertainty_rad,
        )
    ):
        raise ValueError(
            "laser_wavelength_uncertainty_nm and scattering_angle_uncertainty_rad "
            "require an explicitly selected physical_model or projected_evdf_options"
        )
    if physical_model is None and projected_evdf_options is None and laser_angle_covariance_nm_rad != 0.0:
        raise ValueError(
            "laser_angle_covariance_nm_rad requires an explicitly selected physical_model "
            "or projected_evdf_options"
        )
    if physical_model is None and projected_evdf_options is None and any(
        value is not None for value in (
            model_discrepancy_covariance, systematic_covariance,
        )
    ):
        raise ValueError(
            "model_discrepancy_covariance and systematic_covariance require "
            "either an explicitly selected physical_model or projected_evdf_options"
        )

    # Kappa and relativistic Maxwell-Juttner require their own physical
    # forward models. Never map a Gaussian width to these non-Gaussian models.
    if kinetic_solver_model in {"kappa", "relativistic_maxwell_juttner"}:
        if laser_wavelength_nm is None or scattering_angle_rad is None:
            raise ValueError("laser_wavelength_nm and scattering_angle_rad are required for kinetic physical inference")
        if physical_fit_options is not None and not isinstance(physical_fit_options, dict):
            raise ValueError("physical_fit_options must be a mapping when supplied")
        options = dict(physical_fit_options or {})
        # Registry-level inputs are first-class API parameters. Merge them into
        # the native kinetic solver contract while rejecting duplicate sources.
        direct_options = {
            "physical_initial": physical_initial,
            "incident_polarization": incident_polarization,
            "include_compton_recoil": include_compton_recoil,
            "background_model": physical_background_model,
            "model_discrepancy_covariance": model_discrepancy_covariance,
            "systematic_covariance": systematic_covariance,
            "laser_wavelength_uncertainty_nm": laser_wavelength_uncertainty_nm,
            "scattering_angle_uncertainty_rad": scattering_angle_uncertainty_rad,
            "laser_angle_covariance_nm_rad": (
                laser_angle_covariance_nm_rad
                if laser_angle_covariance_nm_rad != 0.0 else None
            ),
        }
        for option_name, option_value in direct_options.items():
            if option_value is None:
                continue
            if option_name in options:
                raise ValueError(
                    f"{option_name} must be supplied either as a top-level argument "
                    "or in physical_fit_options, not both"
                )
            options[option_name] = option_value
        # Explicit seeds are optional: the native kinetic solver derives
        # deterministic moment-based optimizer seeds from this same measured
        # spectrum when they are omitted. Seeds are never reported as data.
        reserved = {
            "physical_model", "instrument_response", "laser_wavelength_nm",
            "scattering_angle_rad", "wavelength_nm", "measured_spectrum",
        }
        conflicts = sorted(reserved.intersection(options))
        if conflicts:
            raise ValueError(
                "physical_fit_options cannot override the selected model, measured spectrum, "
                f"geometry or instrument response: {conflicts}"
            )

        # Preserve the uncertainty supplied to the spectral-distribution API
        # when handing the *same measured samples* to the native Kappa/MJ
        # physical forward fitter.  The fitter uses these as measurement
        # covariance inputs before adding any separately supplied discrepancy
        # or systematic covariance components.
        if uncertainty is not None:
            if "measurement_uncertainty" in options or "measurement_covariance" in options:
                raise ValueError(
                    "Top-level signal_uncertainty cannot be combined with measurement_uncertainty "
                    "or measurement_covariance in physical_fit_options."
                )
            options["measurement_uncertainty"] = uncertainty.copy()
        elif signal_covariance_matrix is not None:
            if "measurement_uncertainty" in options or "measurement_covariance" in options:
                raise ValueError(
                    "Top-level signal_covariance cannot be combined with measurement_uncertainty "
                    "or measurement_covariance in physical_fit_options."
                )
            options["measurement_covariance"] = signal_covariance_matrix.copy()

        from tis.physics.shared.thomson_kinetic_background import fit_noncollective_kinetic_thomson_with_background
        kinetic_fit = fit_noncollective_kinetic_thomson_with_background(
            x, y, physical_model=kinetic_solver_model,
            laser_wavelength_nm=laser_wavelength_nm,
            scattering_angle_rad=scattering_angle_rad,
            instrument_response=response,
            **options,
        )
        result["physical_inference"] = {
            "selected_model": physical_model,
            "solver_model": kinetic_solver_model,
            "status": kinetic_fit.get("status", "completed_with_solver_status"),
            "reportable_as_primary_inference": kinetic_fit.get("primary_result_status") == "identified_from_measurement",
            "fit": kinetic_fit,
            "initialization": {
                "source": kinetic_fit.get("initialization_source", "user_supplied"),
                "physical_initial": kinetic_fit.get("physical_initial"),
                "interpretation": "optimizer seed only; not an inferred plasma measurement",
            },
            "source_spectrum": "same_calibrated_measured_spectrum_as_spectral_distribution",
            "forward_model": "native_finite_bin_kinetic_thomson_model_with_measured_response_and_joint_detector_background",
            "gaussian_width_used_as_temperature": False,
            "limitations": [
                "Kappa is the finite-variance isotropic projected Student-t model, not a general anisotropic or relativistic Kappa EVDF.",
                "Relativistic Maxwell-Juttner uses the selected Thomson/Compton recoil contract and supplied polarization; it is not an unrestricted relativistic EVDF inverse.",
                "Identifiability and covariance are conditional on the supplied response, background basis, and uncertainty model.",
            ],
        }

    # Optional physical interpretation: only an explicitly selected
    # non-relativistic Maxwellian model may map the intrinsic Gaussian
    # forward-fit width to Te. The measured response is already included in
    # fit_model; no scalar instrument-width subtraction is performed.
    if physical_model == "non_collective_maxwellian":
        if laser_wavelength_nm is None or scattering_angle_rad is None:
            raise ValueError("laser_wavelength_nm and scattering_angle_rad are required for Maxwellian physical interpretation")
        laser = float(laser_wavelength_nm)
        angle = float(scattering_angle_rad)
        laser_unc = 0.0 if laser_wavelength_uncertainty_nm is None else float(laser_wavelength_uncertainty_nm)
        angle_unc = 0.0 if scattering_angle_uncertainty_rad is None else float(scattering_angle_uncertainty_rad)
        if not np.isfinite(laser) or laser <= 0.0:
            raise ValueError("laser_wavelength_nm must be positive and finite")
        if not np.isfinite(angle) or not 0.0 < angle < np.pi:
            raise ValueError("scattering_angle_rad must lie strictly between 0 and pi")
        if not np.isfinite(laser_unc) or laser_unc < 0.0 or not np.isfinite(angle_unc) or angle_unc < 0.0:
            raise ValueError("laser/angle uncertainties must be finite and non-negative")
        geometry_cross_covariance = float(laser_angle_covariance_nm_rad)
        if not np.isfinite(geometry_cross_covariance):
            raise ValueError("laser_angle_covariance_nm_rad must be finite")
        geometry_covariance = np.array([[laser_unc**2, geometry_cross_covariance], [geometry_cross_covariance, angle_unc**2]])
        geometry_eigenvalues = np.linalg.eigvalsh(geometry_covariance)
        geometry_scale = max(float(np.max(np.abs(geometry_eigenvalues))), np.finfo(float).tiny)
        if geometry_eigenvalues[0] < -1e-12 * geometry_scale:
            raise ValueError("laser/angle calibration covariance must be positive semidefinite; require |covariance| <= laser_uncertainty * angle_uncertainty")
        q = 2.0 * np.sin(angle / 2.0)
        light_speed = 299792458.0
        electron_rest_energy_eV = 510998.95069
        intrinsic_sigma = float(params[2])
        fitted_center = float(params[1])
        thermal_ratio = intrinsic_sigma / (laser * q)
        temperature_candidate = electron_rest_energy_eV * thermal_ratio**2
        flow_candidate = light_speed * (1.0 - fitted_center / laser) / q
        theta_e = temperature_candidate / electron_rest_energy_eV
        beta_flow = abs(flow_candidate) / light_speed
        # Propagate the fitted (center,sigma) covariance and independent
        # laser/angle calibration errors through the analytic Jacobian.
        physical_covariance = None
        physical_uncertainties = None
        if covariance_valid and np.all(np.isfinite(covariance[np.ix_([1, 2], [1, 2])])):
            cot_half = 1.0 / np.tan(angle / 2.0)
            grad_temperature = np.array([
                0.0, 2.0 * temperature_candidate / intrinsic_sigma,
                -2.0 * temperature_candidate / laser,
                -temperature_candidate * cot_half,
            ])
            grad_flow = np.array([
                -light_speed / (laser * q), 0.0,
                light_speed * fitted_center / (laser**2 * q),
                -0.5 * flow_candidate * cot_half,
            ])
            input_covariance = np.zeros((4, 4), dtype=float)
            input_covariance[:2, :2] = covariance[np.ix_([1, 2], [1, 2])]
            input_covariance[2, 2] = laser_unc**2
            input_covariance[3, 3] = angle_unc**2
            input_covariance[2, 3] = geometry_cross_covariance
            input_covariance[3, 2] = geometry_cross_covariance
            if fit_geometry_cross_covariance_nm2_rad is not None:
                raw_fit_geometry_cross = np.asarray(fit_geometry_cross_covariance_nm2_rad)
                if (raw_fit_geometry_cross.dtype.kind not in "iuf"
                        or raw_fit_geometry_cross.shape != (2, 2)
                        or not np.all(np.isfinite(raw_fit_geometry_cross))):
                    raise ValueError(
                        "fit_geometry_cross_covariance_nm2_rad must be a finite real 2x2 "
                        "cross-covariance for [fitted_center_nm, intrinsic_sigma_nm] "
                        "against [laser_wavelength_nm, scattering_angle_rad]"
                    )
                input_covariance[:2, 2:] = raw_fit_geometry_cross.astype(float, copy=False)
                input_covariance[2:, :2] = raw_fit_geometry_cross.T
            input_covariance = 0.5 * (input_covariance + input_covariance.T)
            joint_eigenvalues = np.linalg.eigvalsh(input_covariance)
            joint_scale = max(float(np.max(np.abs(joint_eigenvalues))), np.finfo(float).tiny)
            if joint_eigenvalues[0] < -1e-10 * joint_scale:
                raise ValueError(
                    "joint fitted-spectrum/laser/angle covariance must be positive semidefinite; "
                    "the fitted-parameter/geometry cross-covariance is physically inconsistent"
                )
            jacobian = np.vstack((grad_temperature, grad_flow))
            physical_covariance = jacobian @ input_covariance @ jacobian.T
            physical_covariance = 0.5 * (physical_covariance + physical_covariance.T)
            physical_uncertainties = {
                "electron_temperature_eV": float(np.sqrt(max(physical_covariance[0, 0], 0.0))),
                "electron_velocity_projection_m_s": float(np.sqrt(max(physical_covariance[1, 1], 0.0))),
            }
        valid_domain = bool(theta_e < 0.01 and beta_flow < 0.1)
        result["physical_inference"] = {
            "selected_model": physical_model,
            "electron_temperature_candidate_eV": float(temperature_candidate) if valid_domain else None,
            "electron_velocity_projection_candidate_m_s": float(flow_candidate) if valid_domain else None,
            "parameter_covariance_order": ["electron_temperature_eV", "electron_velocity_projection_m_s"],
            "parameter_covariance": physical_covariance if valid_domain else None,
            "parameter_standard_uncertainties": physical_uncertainties if valid_domain else None,
            "validity_parameters": {"theta_e": float(theta_e), "abs_beta_flow": float(beta_flow)},
            "validity_limits": {"theta_e_strictly_less_than": 0.01, "abs_beta_flow_strictly_less_than": 0.1},
            "status": "conditional_gaussian_maxwellian_candidate" if valid_domain else "rejected_outside_declared_nonrelativistic_validity_domain",
            "reportable_as_primary_inference": False,
            "formula_temperature_eV": "T_e = (m_e*c^2/e) * (sigma_lambda_intrinsic/(lambda_0*2*sin(theta/2)))^2",
            "formula_velocity_projection_m_s": "v_q = c*(1 - lambda_centroid/lambda_0)/(2*sin(theta/2))",
            "uncertainty_method": "analytic_Jacobian_propagation_from_intrinsic_Gaussian_fit_covariance_and_independent_laser/angle_calibration_uncertainties",
            "assumptions": [
                "explicit non-collective Maxwellian selection",
                "intrinsic Gaussian width from forward convolution with the supplied measured response matrix",
                "non-relativistic elastic Thomson wavelength mapping",
                "laser wavelength and scattering-angle calibration errors are independent of fitted spectral parameters",
                "laser wavelength/scattering-angle calibration cross-covariance is included when supplied",
                "fitted center/width to laser/angle cross-covariance is included when supplied via fit_geometry_cross_covariance_nm2_rad",
                "no model-discrepancy or background-parameter cross-covariance is included unless represented in the supplied fitted-parameter covariance",
            ],
            "limitations": [
                "This is a conditional diagnostic candidate, not a replacement for the canonical joint physical Thomson inference.",
                "Gaussian spectral shape alone cannot identify Kappa index, anisotropy, multiple populations or a general EVDF.",
                "No primary physical result is reported outside the declared asymptotic validity screens.",
            ],
        }
    # The Maxwellian option must reach the canonical measured-spectrum
    # forward fitter when the caller supplies the spatial coordinate and fit
    # controls. The Gaussian-width conversion above remains a clearly labelled
    # diagnostic candidate; it is never promoted to the primary measurement.
    if physical_model in {"non_collective_maxwellian", "collective_maxwellian", "collective_kappa"} and (
        radius_m is not None or physical_fit_options is not None or any(value is not None for value in (
            incident_polarization, include_compton_recoil, physical_background_model,
            model_discrepancy_covariance, systematic_covariance, physical_initial,
        ))
    ):
        if laser_wavelength_nm is None or scattering_angle_rad is None:
            raise ValueError(
                "laser_wavelength_nm and scattering_angle_rad are required for canonical Thomson physical inference"
            )
        if physical_fit_options is not None and not isinstance(physical_fit_options, dict):
            raise ValueError("physical_fit_options must be a mapping for canonical Maxwellian inference")
        options = dict(physical_fit_options or {})
        if radius_m is not None:
            if "radius_m" in options:
                raise ValueError(
                    "radius_m must be supplied either as a top-level argument "
                    "or in physical_fit_options, not both"
                )
            options["radius_m"] = radius_m
        direct_options = {
            "incident_polarization": incident_polarization,
            "include_compton_recoil": include_compton_recoil,
            "background_model": physical_background_model,
            "model_discrepancy_covariance": model_discrepancy_covariance,
            "systematic_covariance": systematic_covariance,
        }
        for option_name, option_value in direct_options.items():
            if option_value is None:
                continue
            if option_name in options:
                raise ValueError(
                    f"{option_name} must be supplied either as a top-level argument "
                    "or in physical_fit_options, not both"
                )
            options[option_name] = option_value
        if physical_initial is not None:
            if physical_model not in {"collective_maxwellian", "collective_kappa"}:
                raise ValueError(
                    "physical_initial is not an optimizer seed for non-collective Maxwellian fits; "
                    "use the native Kappa/Maxwell-Juttner kinetic seed or omit it."
                )
            if not isinstance(physical_initial, dict):
                raise ValueError(
                    "For collective fits, physical_initial must be a mapping of native "
                    "collective solver initialization names to finite initial values."
                )
            allowed_initial = {
                "collective_initial_density_m3",
                "collective_initial_temperature_eV",
            }
            if physical_model == "collective_kappa":
                allowed_initial.add("collective_kappa_initial")
            unknown_initial = sorted(set(physical_initial) - allowed_initial)
            if unknown_initial:
                raise ValueError(
                    f"Unsupported physical_initial keys for {physical_model}: {unknown_initial}. "
                    f"Allowed keys are {sorted(allowed_initial)}."
                )
            for initial_name, initial_value in physical_initial.items():
                if initial_name in options:
                    raise ValueError(
                        f"{initial_name} must be supplied either in physical_initial "
                        "or physical_fit_options, not both"
                    )
                options[initial_name] = initial_value
        if "radius_m" not in options:
            raise ValueError(
                "physical_fit_options must include radius_m for the canonical measured-spectrum Maxwellian fit"
            )
        radius = options.pop("radius_m")
        reserved = {
            "wavelength_nm", "spectra", "laser_wavelength_nm",
            "scattering_angle_rad", "instrument_response", "model",
            "signal_uncertainty", "joint_spectral_covariance",
        }
        conflicts = sorted(reserved.intersection(options))
        if conflicts:
            raise ValueError(
                "physical_fit_options cannot override measured spectrum, selected model, geometry, "
                f"response or top-level uncertainty inputs: {conflicts}"
            )
        radius_array = np.asarray(radius)
        if radius_array.dtype.kind not in "iuf" or radius_array.ndim != 0:
            raise ValueError("physical_fit_options.radius_m must be one finite real scalar for the single spectrum")
        radius_value = float(radius_array)
        if not np.isfinite(radius_value):
            raise ValueError("physical_fit_options.radius_m must be finite")
        if uncertainty is not None and signal_covariance_matrix is not None:
            raise ValueError("internal error: signal uncertainty and covariance are mutually exclusive")
        from .thomson_workflow import analyze_thomson_spectra as canonical_fit
        canonical_kwargs = dict(
            laser_wavelength_nm=float(laser_wavelength_nm),
            scattering_angle_rad=float(scattering_angle_rad),
            laser_wavelength_uncertainty_nm=laser_wavelength_uncertainty_nm,
            scattering_angle_uncertainty_rad=scattering_angle_uncertainty_rad,
            instrument_response=response,
            model=physical_model,
            **options,
        )
        if uncertainty is not None:
            canonical_kwargs["signal_uncertainty"] = uncertainty.reshape(1, -1)
        elif signal_covariance_matrix is not None:
            canonical_kwargs["joint_spectral_covariance"] = signal_covariance_matrix
        canonical_result = canonical_fit(
            x, y.reshape(1, -1), np.asarray([radius_value]), **canonical_kwargs
        )
        channel = canonical_result.get("channels", [{}])[0]
        primary_parameters = {
            item.get("parameter")
            for item in canonical_result.get("result_classification", {})
            .get("channels", [{}])[0].get("primary", [])
        }
        required_primary = (
            {"electron_density_m3", "electron_temperature_eV"}
            if physical_model in {"collective_maxwellian", "collective_kappa"}
            else {"electron_temperature_eV", "electron_velocity_projection_m_s"}
        )
        result["physical_inference"] = {
            "selected_model": physical_model,
            "status": (
                "identified_from_measured_spectrum"
                if required_primary.issubset(primary_parameters)
                else "canonical_fit_completed_with_conditional_or_nonidentifiable_parameters"
            ),
            "reportable_as_primary_inference": required_primary.issubset(primary_parameters),
            "fit": canonical_result,
            "channel_fit": channel,
            "source_spectrum": "same_calibrated_measured_spectrum_as_spectral_distribution",
            "forward_model": (
                "canonical_optical_thomson_forward_fit:"
                + physical_model
            ),
            "gaussian_width_used_as_temperature": False,
            "gaussian_width_role": "independent_descriptive_cross_check_only",
            "fit_configuration": {
                "radius_m": radius_value,
                "background_model": canonical_kwargs.get("background_model", "linear"),
                "measurement_uncertainty_source": (
                    "pointwise_signal_uncertainty" if uncertainty is not None else
                    "full_within_channel_spectral_covariance" if signal_covariance_matrix is not None else
                    "not_supplied"
                ),
            },
            "limitations": [
                "The canonical physical fit uses the measured spectrum and selected detector-background nuisance basis; it does not use Gaussian moments or width as a substitute likelihood.",
                "Absolute electron density remains conditional on absolute scattered-power calibration and complete optical geometry.",
                "A single scattering view identifies only the q-parallel flow projection, not an unrestricted three-dimensional EVDF.",
            ],
        }

    elif physical_model is None:
        result["physical_inference"] = {
            "selected_model": None,
            "status": "not_requested",
            "reportable_as_primary_inference": False,
            "reason": "Spectral moments and Gaussian width remain descriptive unless a physical model and scattering geometry are explicitly selected.",
        }

    # SD-02: connect the same measured spectrum to the native response-aware
    # projected-EVDF inverse. This solves y = R A_q f_q + b, with f_q >= 0
    # and integral(f_q dv) = 1. A single view identifies only the q-parallel
    # marginal, never an unrestricted three-dimensional EVDF.
    if projected_evdf_options is not None:
        if not isinstance(projected_evdf_options, dict):
            raise ValueError("projected_evdf_options must be a mapping")
        if laser_wavelength_nm is None or scattering_angle_rad is None:
            raise ValueError(
                "laser_wavelength_nm and scattering_angle_rad are required for projected EVDF inversion"
            )
        options = dict(projected_evdf_options)
        # Density is not identified by a normalized 1-D EVDF. Accept it only
        # as an explicit measured/independently inferred input.
        heat_flux_density = options.pop("electron_density_m3", None)
        heat_flux_density_uncertainty = options.pop(
            "electron_density_uncertainty_m3", None
        )
        heat_flux_density_mu3_cross_covariance = options.pop(
            "electron_density_mu3_cross_covariance_s_minus3", None
        )
        heat_flux_density_variance_cross_covariance = options.pop(
            "electron_density_variance_cross_covariance_m_minus1_s_minus2", None
        )
        heat_flux_density_relativistic_cross_covariance = options.pop(
            "electron_density_flux_per_density_cross_covariance_W_m2", None
        )
        if heat_flux_density is not None and (
            isinstance(heat_flux_density, (bool, np.bool_))
            or not isinstance(heat_flux_density, (int, float, np.integer, np.floating))
            or not np.isfinite(heat_flux_density)
            or float(heat_flux_density) <= 0.0
        ):
            raise ValueError("projected_evdf_options.electron_density_m3 must be a positive finite scalar")
        if heat_flux_density_uncertainty is not None and (
            isinstance(heat_flux_density_uncertainty, (bool, np.bool_))
            or not isinstance(heat_flux_density_uncertainty, (int, float, np.integer, np.floating))
            or not np.isfinite(heat_flux_density_uncertainty)
            or float(heat_flux_density_uncertainty) < 0.0
        ):
            raise ValueError("projected_evdf_options.electron_density_uncertainty_m3 must be finite and non-negative")
        if heat_flux_density is None and heat_flux_density_uncertainty is not None:
            raise ValueError(
                "electron_density_uncertainty_m3 requires an independently supplied electron_density_m3"
            )
        reserved = {
            "wavelength_nm", "signal", "laser_wavelength_nm",
            "scattering_angle_rad", "instrument_response_matrix",
            "background_signal", "signal_uncertainty", "signal_covariance",
            "background_uncertainty", "background_covariance",
            "signal_background_cross_covariance", "model_discrepancy_covariance",
            "systematic_covariance", "include_compton_recoil", "incident_polarization",
            "scattering_angle_uncertainty_rad",
        }
        conflicts = sorted(reserved.intersection(options))
        if conflicts:
            raise ValueError(
                "projected_evdf_options cannot override the measured spectrum, geometry, "
                f"response, background or top-level covariance inputs: {conflicts}"
            )
        kinematics = options.pop("kinematics", "nonrelativistic")
        if kinematics not in {"nonrelativistic", "relativistic_thomson", "compton"}:
            raise ValueError("projected_evdf_options.kinematics must be nonrelativistic, relativistic_thomson or compton")
        use_relativistic_inverse = kinematics in {"relativistic_thomson", "compton"} or include_compton_recoil is True
        use_compton_recoil = bool(include_compton_recoil) or kinematics == "compton"
        if (
            not use_relativistic_inverse
            and heat_flux_density_relativistic_cross_covariance is not None
        ):
            raise ValueError(
                "electron_density_flux_per_density_cross_covariance_W_m2 "
                "is available only for relativistic Thomson/Compton kinematics"
            )
        if use_relativistic_inverse:
            from tis.physics.shared.thomson_gap_closure import reconstruct_relativistic_projected_thomson_evdf
            velocity_grid = options.pop("velocity_grid_m_s", None)
            velocity_limit = options.pop("velocity_limit_m_s", 8.0e6)
            velocity_points = options.pop("velocity_points", 241)
            if velocity_grid is None:
                if isinstance(velocity_points, (bool, np.bool_)) or not isinstance(velocity_points, (int, np.integer)) or not 41 <= velocity_points <= 2001:
                    raise ValueError("relativistic projected EVDF velocity_points must be an integer from 41 to 2001")
                if isinstance(velocity_limit, (bool, np.bool_)) or not np.isfinite(velocity_limit) or not 0 < velocity_limit < 299792458.0:
                    raise ValueError("relativistic projected EVDF velocity_limit_m_s must lie in (0, c)")
                velocity_grid = np.linspace(-float(velocity_limit), float(velocity_limit), int(velocity_points))
            evdf_solver = reconstruct_relativistic_projected_thomson_evdf
            evdf_kwargs = {
                "wavelength_nm": x, "signal": y,
                "laser_wavelength_nm": float(laser_wavelength_nm),
                "scattering_angle_rad": float(scattering_angle_rad),
                "instrument_response_matrix": response,
                "background_signal": background.copy(),
                "velocity_grid_m_s": velocity_grid,
                "include_compton_recoil": use_compton_recoil,
                "incident_polarization": incident_polarization,
                **options,
            }
        else:
            from tis.physics.shared.thomson_evdf import reconstruct_thomson_evdf
            evdf_solver = reconstruct_thomson_evdf
            evdf_kwargs = {
                "wavelength_nm": x, "signal": y,
                "laser_wavelength_nm": float(laser_wavelength_nm),
                "scattering_angle_rad": float(scattering_angle_rad),
                "instrument_response_matrix": response,
                "background_signal": background.copy(),
                **options,
            }
        geometry_covariance = None
        if use_relativistic_inverse:
            sigma_laser = 0.0 if laser_wavelength_uncertainty_nm is None else float(laser_wavelength_uncertainty_nm)
            sigma_angle = 0.0 if scattering_angle_uncertainty_rad is None else float(scattering_angle_uncertainty_rad)
            cross_geometry = float(laser_angle_covariance_nm_rad)
            geometry_covariance = np.asarray(
                [[sigma_laser**2, cross_geometry], [cross_geometry, sigma_angle**2]],
                dtype=float,
            )
            if not np.all(np.isfinite(geometry_covariance)) or sigma_laser < 0.0 or sigma_angle < 0.0:
                raise ValueError("laser wavelength and scattering-angle uncertainties must be finite and non-negative")
            geometry_scale = max(float(np.max(np.abs(geometry_covariance))), np.finfo(float).tiny)
            if float(np.linalg.eigvalsh(geometry_covariance)[0]) < -1e-10 * geometry_scale:
                raise ValueError("joint laser-wavelength/scattering-angle covariance must be positive semidefinite")
        if not use_relativistic_inverse:
            if scattering_angle_uncertainty_rad is not None:
                evdf_kwargs["scattering_angle_uncertainty_rad"] = float(scattering_angle_uncertainty_rad)
            if laser_wavelength_uncertainty_nm is not None:
                evdf_kwargs["laser_wavelength_uncertainty_nm"] = float(laser_wavelength_uncertainty_nm)
            if laser_angle_covariance_nm_rad != 0.0:
                evdf_kwargs["laser_angle_covariance_nm_rad"] = float(laser_angle_covariance_nm_rad)
        if uncertainty is not None:
            evdf_kwargs["signal_uncertainty"] = uncertainty.copy()
        elif signal_covariance_matrix is not None:
            evdf_kwargs["signal_covariance"] = signal_covariance_matrix.copy()
        if background_uncertainty is not None:
            evdf_kwargs["background_uncertainty"] = background_uncertainty.copy()
        elif background_covariance_matrix is not None:
            evdf_kwargs["background_covariance"] = background_covariance_matrix.copy()
        if signal_background_cross_covariance is not None:
            evdf_kwargs["signal_background_cross_covariance"] = cross_covariance.copy()
        # Keep the same additive spectral discrepancy/systematic terms in the
        # inverse EVDF likelihood as in the physical fit. These are independent
        # covariance components by contract; the EVDF solver validates PSD and
        # the complete residual covariance before whitening.
        if model_discrepancy_covariance is not None:
            evdf_kwargs["model_discrepancy_covariance"] = np.asarray(
                model_discrepancy_covariance, dtype=float
            ).copy()
        if systematic_covariance is not None:
            evdf_kwargs["systematic_covariance"] = np.asarray(
                systematic_covariance, dtype=float
            ).copy()
        result["projected_evdf_inference"] = evdf_solver(**evdf_kwargs)
        # The covariance inputs above are now present in evdf_kwargs, so the
        # geometry sensitivity solves use exactly the same spectral likelihood
        # as the nominal inverse. Keep regularization fixed at its nominal
        # selected value to isolate calibration sensitivity.
        if use_relativistic_inverse and np.any(geometry_covariance != 0.0):
            nominal_inverse = result["projected_evdf_inference"]
            nominal_regularization = float(nominal_inverse["regularization_strength"])
            nominal_pdf = nominal_inverse.get("projected_evdf_s_m")
            if nominal_pdf is None:
                nominal_pdf = nominal_inverse.get("regularized_candidate_evdf_s_m")
            if nominal_pdf is None:
                raise ValueError("relativistic geometry propagation requires a returned projected EVDF")
            nominal_pdf = np.asarray(nominal_pdf, dtype=float)
            sigma_laser = float(np.sqrt(geometry_covariance[0, 0]))
            sigma_angle = float(np.sqrt(geometry_covariance[1, 1]))
            cross_geometry = float(geometry_covariance[0, 1])
            derivative_columns = []
            perturbations = (
                (0, max(abs(float(laser_wavelength_nm))*1e-6, sigma_laser*1e-2, 1e-9)),
                (1, max(1e-6, sigma_angle*1e-2)),
            )
            for coordinate, step in perturbations:
                if geometry_covariance[coordinate, coordinate] == 0.0 and not np.any(geometry_covariance[coordinate, :] != 0.0):
                    derivative_columns.append(np.zeros_like(nominal_pdf))
                    continue
                plus_kwargs = dict(evdf_kwargs)
                minus_kwargs = dict(evdf_kwargs)
                plus_kwargs["regularization_strength"] = nominal_regularization
                minus_kwargs["regularization_strength"] = nominal_regularization
                if coordinate == 0:
                    if float(laser_wavelength_nm) - step <= 0.0:
                        raise ValueError("laser wavelength uncertainty is outside the local positive-wavelength domain")
                    plus_kwargs["laser_wavelength_nm"] = float(laser_wavelength_nm) + step
                    minus_kwargs["laser_wavelength_nm"] = float(laser_wavelength_nm) - step
                else:
                    if not 0.0 < float(scattering_angle_rad) - step < np.pi or not 0.0 < float(scattering_angle_rad) + step < np.pi:
                        raise ValueError("scattering-angle uncertainty is outside the local (0, pi) geometry domain")
                    plus_kwargs["scattering_angle_rad"] = float(scattering_angle_rad) + step
                    minus_kwargs["scattering_angle_rad"] = float(scattering_angle_rad) - step
                plus_result = evdf_solver(**plus_kwargs)
                minus_result = evdf_solver(**minus_kwargs)
                def _candidate_pdf(item):
                    value = item.get("projected_evdf_s_m")
                    if value is None:
                        value = item.get("regularized_candidate_evdf_s_m")
                    if value is None:
                        raise ValueError("relativistic geometry sensitivity solve did not return a projected EVDF")
                    return np.asarray(value, dtype=float)
                plus_pdf = _candidate_pdf(plus_result)
                minus_pdf = _candidate_pdf(minus_result)
                if plus_pdf.shape != nominal_pdf.shape or minus_pdf.shape != nominal_pdf.shape:
                    raise ValueError("relativistic geometry sensitivity changed the EVDF velocity-grid shape")
                derivative_columns.append((plus_pdf - minus_pdf) / (2.0 * step))
            geometry_jacobian = np.column_stack(derivative_columns)
            geometry_evdf_covariance = geometry_jacobian @ geometry_covariance @ geometry_jacobian.T
            geometry_evdf_covariance = 0.5 * (geometry_evdf_covariance + geometry_evdf_covariance.T)
            candidate_covariance = nominal_inverse.get("regularized_candidate_covariance")
            if candidate_covariance is None:
                candidate_covariance = nominal_inverse.get("projected_evdf_covariance")
            if candidate_covariance is not None:
                candidate_covariance = np.asarray(candidate_covariance, dtype=float)
                if candidate_covariance.shape != geometry_evdf_covariance.shape:
                    raise ValueError("relativistic EVDF covariance shape does not match geometry sensitivity")
                total_candidate_covariance = candidate_covariance + geometry_evdf_covariance
                nominal_inverse["regularized_candidate_covariance_including_geometry"] = total_candidate_covariance
                nominal_inverse["regularized_candidate_standard_uncertainty_including_geometry_s_per_m"] = np.sqrt(np.maximum(np.diag(total_candidate_covariance), 0.0))
                if nominal_inverse.get("projected_evdf_s_m") is not None:
                    nominal_inverse["evdf_covariance_including_geometry"] = total_candidate_covariance
                    nominal_inverse["projected_evdf_covariance_including_geometry"] = total_candidate_covariance
                    nominal_inverse["projected_evdf_standard_uncertainty_including_geometry_s_per_m"] = np.sqrt(np.maximum(np.diag(total_candidate_covariance), 0.0))
            nominal_inverse["geometry_uncertainty_covariance_included"] = True
            nominal_inverse["scattering_geometry_covariance_status"] = "first_order_central_finite_difference_fixed_regularization"
            nominal_inverse["laser_wavelength_uncertainty_nm"] = sigma_laser
            nominal_inverse["scattering_angle_uncertainty_rad"] = sigma_angle
            nominal_inverse["laser_angle_covariance_nm_rad"] = cross_geometry
            nominal_inverse["laser_angle_geometry_covariance"] = geometry_covariance
            nominal_inverse["evdf_geometry_sensitivity_jacobian"] = geometry_jacobian
            nominal_inverse["evdf_geometry_covariance"] = geometry_evdf_covariance
            nominal_inverse["geometry_sensitivity_regularization_strength"] = nominal_regularization
            nominal_inverse["geometry_covariance_independent_of_spectral_noise_assumed"] = True
            nominal_inverse["geometry_uncertainty_equations"] = {
                "parameter_covariance": "C_g = [[sigma_lambda0^2, Cov(lambda0,theta)], [Cov(lambda0,theta), sigma_theta^2]]",
                "evdf_sensitivity": "J_g[:,0] = d f_q / d lambda0; J_g[:,1] = d f_q / d theta",
                "evdf_covariance": "C_f,total = C_f,spectral + J_g C_g J_g^T",
                "method": "central finite-difference Jacobian of the exact relativistic forward/inverse operator at fixed selected regularization strength",
                "scope": "local first-order calibration covariance for the one-dimensional q-parallel EVDF; response, background and spectral covariance held fixed",
            }
        elif use_relativistic_inverse:
            result["projected_evdf_inference"]["geometry_uncertainty_covariance_included"] = False
        result["projected_evdf_inference"]["source_spectrum"] = (
            "same_calibrated_measured_spectrum_as_spectral_distribution"
        )
        result["projected_evdf_inference"]["inference_scope"] = (
            "one_dimensional_q_parallel_velocity_marginal_only"
        )
        result["projected_evdf_inference"]["gaussian_width_used_as_evdf"] = False
        result["projected_evdf_inference"]["kinematic_model"] = ("exact_relativistic_compton" if use_compton_recoil else "exact_relativistic_thomson" if use_relativistic_inverse else "nonrelativistic_thomson")
        # Cross-check the reconstructed q-parallel EVDF against measured spectral moments.
        # In the non-relativistic Thomson limit: lambda=lambda0*(1-q*v_parallel/c).
        # This is a forward-model consistency diagnostic, never a Gaussian Te estimator.
        inverse = result["projected_evdf_inference"]
        # Both inverse implementations expose the same q-parallel velocity axis.
        # The relativistic solver deliberately withholds its primary PDF when the
        # data-only operator is rank deficient, but still returns a conditional
        # regularized candidate. Use that candidate only with an explicit
        # conditional status; never silently discard it or promote it to primary.
        velocity_grid = np.asarray(inverse["velocity_parallel_m_s"], dtype=float)
        if use_relativistic_inverse:
            primary_pdf = inverse.get("projected_evdf_s_m")
            candidate_pdf = inverse.get("regularized_candidate_evdf_s_m")
            projected_pdf = primary_pdf if primary_pdf is not None else candidate_pdf
            evdf_primary_identified = primary_pdf is not None
            moment_covariance_source = (
                inverse.get("evdf_covariance_including_geometry")
                if evdf_primary_identified else None
            )
            if moment_covariance_source is None and evdf_primary_identified:
                moment_covariance_source = inverse.get("projected_evdf_covariance")
        else:
            projected_pdf = inverse.get("evdf_parallel_s_per_m")
            # A regularized inverse is not promoted to a data-identified
            # distribution merely because the solver omitted an explicit
            # primary-result declaration. Fail closed: only a solver that
            # certifies measurement identifiability can produce primary
            # physical moments.
            evdf_primary_identified = (
                inverse.get("primary_result_status") == "identified_from_measurement"
            )
            if not evdf_primary_identified:
                inverse.setdefault(
                    "primary_result_status",
                    "not_fully_identifiable_from_measured_spectrum",
                )
                inverse.setdefault(
                    "primary_result_status_reason",
                    "The inverse solver did not explicitly certify data identifiability; "
                    "the regularized projected EVDF and its moments remain conditional "
                    "on the selected velocity grid, response, background and regularization.",
                )
            moment_covariance_source = inverse.get("evdf_covariance_including_geometry")
            if moment_covariance_source is None:
                moment_covariance_source = inverse.get("evdf_covariance")
        if projected_pdf is None:
            raise ValueError("Projected EVDF solver returned neither an identified distribution nor a declared regularized candidate")
        projected_pdf = np.asarray(projected_pdf, dtype=float)
        if (velocity_grid.ndim != 1 or projected_pdf.shape != velocity_grid.shape
                or not np.all(np.isfinite(velocity_grid))
                or not np.all(np.isfinite(projected_pdf)) or np.any(projected_pdf < 0.0)):
            raise ValueError("Projected EVDF returned an invalid probability density")
        # Never fabricate density from the normalized EVDF.
        moment_summary = _projected_evdf_physical_moments(
            velocity_grid, projected_pdf, moment_covariance_source,
            electron_density_m3=heat_flux_density,
            electron_density_uncertainty_m3=heat_flux_density_uncertainty,
            electron_density_mu3_cross_covariance_s_minus3=(
                heat_flux_density_mu3_cross_covariance
            ),
            electron_density_variance_cross_covariance_m_minus1_s_minus2=(
                heat_flux_density_variance_cross_covariance
            ),
        )
        # Higher EVDF moments are especially sensitive to unresolved velocity
        # tails. Report a separate deterministic grid-domain sensitivity; do
        # not fold it into statistical covariance or call it a confidence band.
        moment_summary["velocity_grid_truncation_sensitivity"] = (
            _projected_evdf_grid_truncation_sensitivity(
                velocity_grid, projected_pdf
            )
        )
        if use_relativistic_inverse:
            # Do not interpret the non-relativistic variance/heat-flux closure
            # as relativistic thermodynamics. Add exact lab-frame kinetic
            # moments and explicitly withhold the non-relativistic heat flux.
            moment_summary["relativistic_lab_frame_moments"] = (
                _projected_evdf_relativistic_lab_moments(
                    velocity_grid,
                    projected_pdf,
                    moment_covariance_source,
                    electron_density_m3=heat_flux_density,
                    electron_density_uncertainty_m3=heat_flux_density_uncertainty,
                    electron_density_flux_per_density_cross_covariance_W_m2=(
                        heat_flux_density_relativistic_cross_covariance
                    ),
                )
            )
            moment_summary["nonrelativistic_temperature_validity"] = (
                "outside_declared_nonrelativistic_closure"
            )
            moment_summary["nonrelativistic_heat_flux_validity"] = (
                "withheld_for_relativistic_kinematics"
            )
            moment_summary["directional_equivalent_temperature_eV"] = None
            moment_summary["mean_random_kinetic_energy_parallel_eV"] = None
            moment_summary["random_kinetic_energy_parallel_variance_eV2"] = None
            moment_summary["parallel_projected_heat_flux_per_density_W_m"] = None
            moment_summary["parallel_projected_heat_flux_per_density_standard_uncertainty_W_m"] = None
            moment_summary["parallel_projected_heat_flux_W_m2"] = None
            moment_summary["parallel_projected_heat_flux_standard_uncertainty_W_m2"] = None
            moment_summary["parallel_projected_pressure_Pa"] = None
            moment_summary["parallel_projected_pressure_standard_uncertainty_Pa"] = None
            moment_summary["parallel_pressure_uncertainty_assumption"] = "withheld_for_relativistic_kinematics"
            # The joint P_qq / q_q^(1D) covariance is derived from the
            # non-relativistic closures P_qq=m_e*n_e*sigma_q^2 and
            # q_q^(1D)=m_e*n_e*mu_3,q/2. Do not expose it for relativistic
            # kinematics, where the exact lab-frame energy-flux moments use
            # Lorentz energy and the non-relativistic closures are withheld.
            moment_summary["parallel_pressure_heat_flux_joint_covariance"] = None
            moment_summary["parallel_pressure_heat_flux_joint_standard_uncertainty"] = None
            moment_summary["density_evdf_moment_joint_covariance"] = None
            moment_summary["parallel_pressure_heat_flux_covariance_status"] = (
                "withheld_for_relativistic_kinematics"
            )
            moment_summary["heat_flux_physical_scope"] = (
                "not_inferred; relativistic lab-frame energy flux is reported separately"
            )
        moment_summary["status"] = (
            "identified_from_measurement" if evdf_primary_identified
            else "conditional_regularized_candidate_not_primary"
        )
        moment_summary["primary_result_status"] = (
            "identified_from_measurement" if evdf_primary_identified
            else "not_fully_identifiable_from_measured_spectrum"
        )
        inverse["projected_evdf_physical_moments"] = moment_summary
        model_averaged_summary = _model_averaged_projected_evdf_moments(
            velocity_grid,
            inverse.get("parametric_model_selection_uncertainty"),
        )
        if model_averaged_summary is not None:
            inverse["model_averaged_projected_evdf_physical_moments"] = (
                model_averaged_summary
            )
        inverse["moment_candidate_used"] = not evdf_primary_identified
        from scipy.integrate import trapezoid
        evdf_norm = float(trapezoid(projected_pdf, velocity_grid))
        if not np.isfinite(evdf_norm) or evdf_norm <= 0.0:
            raise ValueError("Projected EVDF has non-positive integrated probability")
        normalized_pdf = projected_pdf / evdf_norm
        evdf_mean = moment_summary["mean_velocity_parallel_m_s"]
        evdf_variance = moment_summary["velocity_parallel_variance_m2_s2"]
        q = 2.0 * np.sin(float(scattering_angle_rad) / 2.0)
        c_light = 299792458.0
        if use_relativistic_inverse:
            fitted_scattered = np.asarray(inverse.get("fitted_scattered_spectrum"), dtype=float)
            if fitted_scattered.shape != x.shape or not np.all(np.isfinite(fitted_scattered)):
                raise ValueError("Relativistic projected EVDF solver must return a finite fitted_scattered_spectrum on the measured wavelength grid")
            forward_moments = _moment_statistics(x, fitted_scattered + background, None, None, background)
            predicted_centroid = float(forward_moments["center"])
            predicted_variance = float(forward_moments["variance"])
            closure = {
                "status": (
                    "relativistic_response_aware_moment_closure"
                    if evdf_primary_identified
                    else "conditional_relativistic_response_aware_moment_closure"
                ),
                "evdf_inference_status": moment_summary["status"],
                "regularized_candidate_used": not evdf_primary_identified,
                "projected_evdf_physical_moments": moment_summary,
                "kinematics": "exact_relativistic_single_electron_thomson_or_compton",
                "recoil_included": bool(use_compton_recoil),
                "response_forward_modelled_centroid_nm": predicted_centroid,
                "response_forward_modelled_sigma_nm": float(np.sqrt(max(predicted_variance, 0.0))),
                "measured_spectral_centroid_nm": float(center),
                "measured_spectral_sigma_nm": float(sigma_observed),
                "centroid_closure_residual_nm": float(center - predicted_centroid),
                "variance_closure_residual_nm2": float(variance_observed - predicted_variance),
                "instrument_response_in_closure": True,
                "background_model_shared_with_measured_moments": True,
                "comparison_performed": True,
                "interpretation": "Exact relativistic forward-model moments are compared after the same detector response and background convention; no non-relativistic wavelength-velocity formula is applied.",
            }
        elif float(np.max(np.abs(velocity_grid))) >= 0.1 * c_light:
            closure = {"status": "outside_nonrelativistic_doppler_closure_domain",
                       "comparison_performed": False, "evdf_mean_velocity_parallel_m_s": evdf_mean,
                       "evdf_variance_velocity_parallel_m2_s2": evdf_variance}
        else:
            # The EVDF moments predict the *intrinsic* Doppler distribution.
            # The measured moments, however, include the instrument response.
            # Compare like with like by taking moments of the EVDF solver's
            # response-forward-modelled spectrum on the measured wavelength
            # grid.  The inverse solver's fitted_spectrum is the scattered
            # component after the measured response; the supplied background
            # is added only so _moment_statistics can apply the same explicit
            # background subtraction and finite-volume quadrature as the data.
            intrinsic_centroid = float(laser_wavelength_nm) * (
                1.0 - q * evdf_mean / c_light
            )
            intrinsic_variance = (
                float(laser_wavelength_nm) * q / c_light
            )**2 * evdf_variance
            fitted_scattered = np.asarray(inverse.get("fitted_spectrum"), dtype=float)
            if (fitted_scattered.shape != x.shape
                    or not np.all(np.isfinite(fitted_scattered))):
                raise ValueError(
                    "Projected EVDF solver must return a finite fitted_spectrum "
                    "on the measured wavelength grid for response-aware moment closure"
                )
            forward_moments = _moment_statistics(
                x, fitted_scattered + background, None, None, background
            )
            predicted_centroid = float(forward_moments["center"])
            predicted_variance = float(forward_moments["variance"])
            closure = {
                "status": (
                    "identified_response_aware_moment_closure"
                    if evdf_primary_identified
                    else "conditional_response_aware_moment_closure"
                ),
                "primary_result_status": (
                    "identified_from_measurement"
                    if evdf_primary_identified
                    else "not_fully_identifiable_from_measured_spectrum"
                ),
                "closure_is_primary": bool(evdf_primary_identified),
                "velocity_quadrature": "nonuniform_trapezoidal_finite_volume_nodal_density",
                "velocity_probability_normalization": evdf_norm,
                "intrinsic_doppler_formula": "lambda=lambda_0*(1-q*v_parallel/c), q=2*sin(theta/2)",
                "evdf_mean_velocity_parallel_m_s": evdf_mean,
                "evdf_variance_velocity_parallel_m2_s2": evdf_variance,
                "intrinsic_evdf_predicted_centroid_nm": intrinsic_centroid,
                "intrinsic_evdf_predicted_sigma_nm": float(np.sqrt(max(intrinsic_variance, 0.0))),
                "response_forward_modelled_centroid_nm": predicted_centroid,
                "response_forward_modelled_sigma_nm": float(np.sqrt(max(predicted_variance, 0.0))),
                "measured_spectral_centroid_nm": float(center),
                "measured_spectral_sigma_nm": float(sigma_observed),
                "centroid_closure_residual_nm": float(center - predicted_centroid),
                "variance_closure_residual_nm2": float(variance_observed - predicted_variance),
                "instrument_response_in_closure": True,
                "background_model_shared_with_measured_moments": True,
                "comparison_performed": True,
                "interpretation": (
                    "Measured moments are compared with moments of the reconstructed "
                    "EVDF after the same measured instrument-response forward operator "
                    "and explicit background convention. Intrinsic EVDF moments are "
                    "reported separately; they must not be compared directly with "
                    "response-broadened measured moments."
                ),
            }
        inverse["spectral_moment_closure"] = closure

    return result
