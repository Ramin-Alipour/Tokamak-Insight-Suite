"""Non-parametric 1-D projected electron-velocity reconstruction from optical Thomson spectra.

This is an inverse problem on calibrated measured spectra, not a calibration or
measurement-correction routine. A single scattering geometry identifies only
the marginal along the scattering vector, never an unrestricted 3-D EVDF.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import lsq_linear, least_squares


_C = 299_792_458.0


def _finite_vector(values, name, minimum=9):
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size < minimum or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real one-dimensional array with at least {minimum} samples")
    out = raw.astype(float, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _response_matrix(values, n, *, allow_finite_window_loss=False):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError("instrument_response_matrix must contain real numeric values")
    response = raw.astype(float, copy=False)
    if response.shape != (n, n) or not np.all(np.isfinite(response)) or np.any(response < 0):
        raise ValueError("instrument_response_matrix must be finite, non-negative and square on the measured wavelength grid")
    sums = response.sum(axis=0)
    if np.any(sums <= 0):
        raise ValueError("every instrument-response column must have positive integrated response")
    if allow_finite_window_loss:
        if np.any(sums > 1.0 + 1e-8):
            raise ValueError(
                "finite-window instrument-response columns must have integrated "
                "probability no greater than one; missing edge probability is "
                "preserved and never renormalized"
            )
    elif not np.allclose(sums, 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError(
            "measured instrument-response matrix columns must already sum to one; "
            "set allow_finite_window_response_loss=True only for a calibrated "
            "finite-window operator whose missing edge probability is known"
        )
    return response


def _wavelength_bin_widths(wavelength):
    """Return midpoint finite-volume bin widths for a calibrated wavelength axis."""
    axis = np.asarray(wavelength, dtype=float)
    if (axis.ndim != 1 or axis.size < 2 or np.any(~np.isfinite(axis))
            or np.any(np.diff(axis) <= 0.0)):
        raise ValueError("wavelength axis must be finite, one-dimensional and strictly increasing")
    edges = np.empty(axis.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (axis[:-1] + axis[1:])
    edges[0] = axis[0] - 0.5 * (axis[1] - axis[0])
    edges[-1] = axis[-1] + 0.5 * (axis[-1] - axis[-2])
    widths = np.diff(edges)
    if np.any(widths <= 0.0):
        raise ValueError("wavelength axis must define positive finite-volume bin widths")
    return widths


def _normalize_evdf_coefficients(coefficients, velocity):
    """Normalize non-negative velocity-bin coefficients using trapezoidal weights.

    Returns the normalized density and its exact Jacobian with respect to the
    unnormalized coefficients. Endpoint half-weights are essential because
    the reported density is normalized with trapezoidal integration.
    """
    values = np.asarray(coefficients, dtype=float)
    grid = np.asarray(velocity, dtype=float)
    if (values.ndim != 1 or grid.shape != values.shape or values.size < 2
            or np.any(~np.isfinite(values)) or np.any(values < 0.0)
            or np.any(~np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0)):
        raise ValueError("coefficients and velocity must be matching finite non-negative/strictly increasing vectors")
    quadrature_weights = np.empty(values.size, dtype=float)
    intervals = np.diff(grid)
    quadrature_weights[0] = 0.5 * intervals[0]
    quadrature_weights[-1] = 0.5 * intervals[-1]
    quadrature_weights[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    weighted_sum = float(quadrature_weights @ values)
    if not np.isfinite(weighted_sum) or weighted_sum <= np.finfo(float).tiny:
        raise ValueError("EVDF coefficients must have positive trapezoidal integral")
    distribution = values / weighted_sum
    jacobian = (
        np.eye(values.size) * weighted_sum
        - np.outer(values, quadrature_weights)
    ) / weighted_sum**2
    return distribution, jacobian


def _velocity_quadrature_weights(velocity):
    """Trapezoidal finite-volume measure for nodal EVDF density coefficients.

    The inverse coefficients represent f(v) [s/m], not discrete probability
    masses. Therefore each monochromatic Doppler kernel must be weighted by
    its velocity-space quadrature measure when approximating
    S(lambda) = integral f(v) K(lambda | v) dv.
    """
    grid = np.asarray(velocity, dtype=float)
    if (grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0.0)):
        raise ValueError("velocity grid must be finite, strictly increasing and contain at least two nodes")
    intervals = np.diff(grid)
    weights = np.empty(grid.size, dtype=float)
    weights[0] = 0.5 * intervals[0]
    weights[-1] = 0.5 * intervals[-1]
    weights[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    return weights


def _projected_evdf_forward_matrix(wavelength, velocity, response, laser_wavelength_nm, q_over_ki):
    """Build the finite-volume Doppler/response operator for a nodal 1-D EVDF.

    Each column is a unit-integral monochromatic line mapped to wavelength
    bins, convolved by the measured response, and multiplied by the
    trapezoidal velocity-space quadrature weight. Thus the matrix acts on
    nodal probability densities and approximates the physical velocity
    integral rather than an unweighted sum over velocity nodes.
    """
    x = _finite_vector(wavelength, "wavelength_nm")
    v = _finite_vector(velocity, "velocity_grid_m_s", minimum=2)
    matrix = np.asarray(response, dtype=float)
    if (matrix.shape != (x.size, x.size) or not np.all(np.isfinite(matrix))
            or np.any(matrix < 0.0)):
        raise ValueError("composed instrument/source response must be finite, non-negative and square on the measured wavelength grid")
    column_sums = matrix.sum(axis=0)
    if np.any(column_sums <= 0.0) or np.any(column_sums > 1.0 + 1e-8):
        raise ValueError("composed instrument/source response columns must have positive area no greater than one; finite-window source loss is preserved")
    laser = float(laser_wavelength_nm)
    q_factor = float(q_over_ki)
    if not np.isfinite(laser) or laser <= 0.0 or not np.isfinite(q_factor) or q_factor <= 0.0:
        raise ValueError("laser wavelength and scattering-vector magnitude must be finite and positive")
    centres = laser * (1.0 - q_factor * v / _C)
    if np.any(centres < x[0]) or np.any(centres > x[-1]):
        raise ValueError("velocity grid maps outside the measured wavelength interval; narrow the velocity grid or widen the measured spectral window")
    widths = _wavelength_bin_widths(x)
    latent = np.zeros((x.size, v.size), dtype=float)
    for j, centre in enumerate(centres):
        right = int(np.searchsorted(x, centre, side="right"))
        if right == 0:
            latent[0, j] = 1.0 / widths[0]
        elif right >= x.size:
            latent[-1, j] = 1.0 / widths[-1]
        else:
            left = right - 1
            fraction = (centre - x[left]) / (x[right] - x[left])
            latent[left, j] = (1.0 - fraction) / widths[left]
            latent[right, j] = fraction / widths[right]
    response_projected = matrix @ (latent * widths[:, None])
    response_projected /= widths[:, None]
    velocity_weights = _velocity_quadrature_weights(v)
    forward = response_projected * velocity_weights[None, :]
    return forward, {
        "wavelength_bin_widths_nm": widths,
        "velocity_quadrature_weights_m_s": velocity_weights,
        "mapped_line_centres_nm": centres,
        "column_integrated_spectral_power_per_unit_evdf": (
            np.sum(forward * widths[:, None], axis=0)
        ),
    }


def _piecewise_linear_polynomial_weights(velocity, power, center_m_s=0.0):
    """Exact interval weights for polynomial moments of a linear EVDF.

    Returns w such that w @ f equals integral (v-center)**power f(v) dv.
    Three-point Gauss-Legendre quadrature is exact through power four; the
    four-point rule is exact through power six because the interval integrand
    is a polynomial of degree power+1.
    """
    grid = np.asarray(velocity, dtype=float)
    if (grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0.0)):
        raise ValueError("velocity grid must be finite, strictly increasing and contain at least two nodes")
    if (isinstance(power, (bool, np.bool_))
            or not isinstance(power, (int, np.integer))
            or not 0 <= int(power) <= 6):
        raise ValueError("piecewise-linear polynomial moment power must be an integer from zero to six")
    center = float(center_m_s)
    if not np.isfinite(center):
        raise ValueError("moment center must be finite")
    nodes, quadrature = np.polynomial.legendre.leggauss(3 if int(power) <= 4 else 4)
    result = np.zeros(grid.size, dtype=float)
    for index, (left, right) in enumerate(zip(grid[:-1], grid[1:])):
        half_width = 0.5 * (right - left)
        midpoint = 0.5 * (right + left)
        points = midpoint + half_width * nodes
        left_basis = (right - points) / (right - left)
        right_basis = (points - left) / (right - left)
        weighted_power = half_width * quadrature * (points - center) ** int(power)
        result[index] += float(weighted_power @ left_basis)
        result[index + 1] += float(weighted_power @ right_basis)
    return result


def _piecewise_linear_evdf_moments(velocity, distribution):
    """Return exact normalized moments through fourth order for a linear EVDF."""
    grid = np.asarray(velocity, dtype=float)
    pdf = np.asarray(distribution, dtype=float)
    if (pdf.shape != grid.shape or pdf.ndim != 1 or np.any(~np.isfinite(pdf))
            or np.any(pdf < 0.0)):
        raise ValueError("EVDF moments require a finite non-negative density matching the velocity grid")
    weights = [_piecewise_linear_polynomial_weights(grid, power) for power in range(5)]
    normalization = float(weights[0] @ pdf)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("EVDF must have positive finite probability integral")
    raw = np.asarray([float(weight @ pdf) / normalization for weight in weights])
    mean = raw[1]
    variance_weights = _piecewise_linear_polynomial_weights(grid, 2, mean)
    third_weights = _piecewise_linear_polynomial_weights(grid, 3, mean)
    fourth_weights = _piecewise_linear_polynomial_weights(grid, 4, mean)
    variance = float(variance_weights @ pdf) / normalization
    third = float(third_weights @ pdf) / normalization
    fourth = float(fourth_weights @ pdf) / normalization
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("EVDF has non-positive or non-finite velocity variance")
    sigma = float(np.sqrt(variance))
    raw_gradients = [
        (weights[index] - raw[index] * weights[0]) / normalization
        for index in range(1, 5)
    ]
    g1, g2, g3, g4 = raw_gradients
    variance_gradient = g2 - 2.0 * mean * g1
    third_gradient = g3 - 3.0 * mean * g2 + (-3.0 * raw[2] + 6.0 * mean**2) * g1
    fourth_gradient = (
        g4 - 4.0 * mean * g3 + 6.0 * mean**2 * g2
        + (-4.0 * raw[3] + 12.0 * mean * raw[2] - 12.0 * mean**3) * g1
    )
    skewness_gradient = (
        third_gradient / variance**1.5
        - 1.5 * third * variance_gradient / variance**2.5
    )
    kurtosis_gradient = (
        fourth_gradient / variance**2
        - 2.0 * fourth * variance_gradient / variance**3
    )
    electron_mass = 9.1093837139e-31
    elementary_charge = 1.602176634e-19
    moment_jacobian = np.vstack((
        g1,
        variance_gradient,
        variance_gradient / (2.0 * sigma),
        (electron_mass / elementary_charge) * variance_gradient,
        third_gradient,
        fourth_gradient,
        skewness_gradient,
        kurtosis_gradient,
    ))
    return {
        "normalization": normalization,
        "raw_moments": raw,
        "mean": float(mean),
        "variance": float(variance),
        "sigma": sigma,
        "third": float(third),
        "fourth": float(fourth),
        "skewness": float(third / sigma**3),
        "excess_kurtosis": float(fourth / variance**2 - 3.0),
        "normalization_weights": weights[0],
        "raw_moment_weights": weights[1:],
        "moment_jacobian": moment_jacobian,
    }


def _piecewise_linear_evdf_moments_through_sixth(velocity, distribution):
    """Return exact normalized central moments through sixth order and Jacobian.

    The EVDF is represented by its piecewise-linear interpolant on the supplied
    velocity grid. Every polynomial moment is integrated interval-by-interval
    with exact polynomial weights. The Jacobian includes the dependence of the
    central moments on the inferred mean and the unit-normalization constraint.
    """
    grid = np.asarray(velocity, dtype=float)
    pdf = np.asarray(distribution, dtype=float)
    if (grid.ndim != 1 or grid.size < 3 or pdf.shape != grid.shape
            or np.any(~np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0)
            or np.any(~np.isfinite(pdf)) or np.any(pdf < 0.0)):
        raise ValueError("EVDF moments require a finite non-negative density on a strictly increasing velocity grid")
    raw_weights = [_piecewise_linear_polynomial_weights(grid, power) for power in range(7)]
    normalization = float(raw_weights[0] @ pdf)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("EVDF must have positive finite probability integral")
    raw = np.asarray([float(weight @ pdf) / normalization for weight in raw_weights])
    mean = float(raw[1])
    mean_gradient = (raw_weights[1] - raw[1] * raw_weights[0]) / normalization
    central = {0: 1.0, 1: 0.0}
    central_weights = {}
    central_gradients = {}
    for order in range(2, 7):
        weights = _piecewise_linear_polynomial_weights(grid, order, mean)
        value = float(weights @ pdf) / normalization
        fixed_center_gradient = (weights - value * raw_weights[0]) / normalization
        gradient = fixed_center_gradient - order * central[order - 1] * mean_gradient
        central[order] = value
        central_weights[order] = weights
        central_gradients[order] = gradient
    variance = float(central[2])
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("EVDF has non-positive or non-finite velocity variance")
    sigma = float(np.sqrt(variance))
    third = float(central[3])
    fourth = float(central[4])
    fifth = float(central[5])
    sixth = float(central[6])
    g2, g3, g4, g5, g6 = (
        central_gradients[order] for order in range(2, 7)
    )
    skewness = third / variance**1.5
    excess_kurtosis = fourth / variance**2 - 3.0
    standardized_fifth = fifth / variance**2.5
    standardized_sixth = sixth / variance**3.0
    standardized_sixth_cumulant = (
        standardized_sixth
        - 15.0 * (fourth / variance**2)
        - 10.0 * skewness**2
        + 30.0
    )
    skewness_gradient = (
        g3 / variance**1.5
        - 1.5 * third * g2 / variance**2.5
    )
    excess_kurtosis_gradient = (
        g4 / variance**2
        - 2.0 * fourth * g2 / variance**3
    )
    standardized_fifth_gradient = (
        g5 / variance**2.5
        - 2.5 * fifth * g2 / variance**3.5
    )
    standardized_sixth_gradient = (
        g6 / variance**3
        - 3.0 * sixth * g2 / variance**4
    )
    fourth_standardized_gradient = (
        g4 / variance**2 - 2.0 * fourth * g2 / variance**3
    )
    sixth_cumulant_gradient = (
        standardized_sixth_gradient
        - 15.0 * fourth_standardized_gradient
        - 20.0 * skewness * skewness_gradient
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
        "standardized_fifth_velocity_moment",
        "standardized_sixth_velocity_moment",
        "standardized_sixth_cumulant",
    )
    moment_jacobian = np.vstack((
        mean_gradient,
        g2,
        g2 / (2.0 * sigma),
        (electron_mass / elementary_charge) * g2,
        g3,
        g4,
        g5,
        g6,
        skewness_gradient,
        excess_kurtosis_gradient,
        standardized_fifth_gradient,
        standardized_sixth_gradient,
        sixth_cumulant_gradient,
    ))
    return {
        "normalization": normalization,
        "raw_moments": raw,
        "mean": mean,
        "variance": variance,
        "sigma": sigma,
        "third": third,
        "fourth": fourth,
        "fifth": fifth,
        "sixth": sixth,
        "skewness": float(skewness),
        "excess_kurtosis": float(excess_kurtosis),
        "standardized_fifth": float(standardized_fifth),
        "standardized_sixth": float(standardized_sixth),
        "standardized_sixth_cumulant": float(standardized_sixth_cumulant),
        "moment_order": moment_order,
        "normalization_weights": raw_weights[0],
        "raw_moment_weights": raw_weights[1:],
        "central_moment_weights": central_weights,
        "moment_jacobian": moment_jacobian,
    }


def _nonuniform_second_derivative_matrix(velocity):
    """Return the three-point second-derivative operator on a monotone grid.

    At interior node i this is 2/(h_left+h_right) times the difference
    between the right and left first-derivative slopes. It is exact for
    quadratic polynomials on arbitrary strictly increasing node locations.
    """
    grid = np.asarray(velocity, dtype=float)
    if (grid.ndim != 1 or grid.size < 3 or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0.0)):
        raise ValueError("velocity grid must be finite, strictly increasing and contain at least three nodes")
    intervals = np.diff(grid)
    operator = np.zeros((grid.size - 2, grid.size), dtype=float)
    for row, (h_left, h_right) in enumerate(zip(intervals[:-1], intervals[1:])):
        factor = 2.0 / (h_left + h_right)
        operator[row, row] = factor / h_left
        operator[row, row + 1] = -factor * (1.0 / h_left + 1.0 / h_right)
        operator[row, row + 2] = factor / h_right
    return operator


def _regularized_active_set_measurement_covariance(
    active_design, active_penalty, regularization_strength, residual_variance=1.0
):
    """Frequentist covariance of a fixed-active-set Tikhonov estimator.

    For whitened observations with unit covariance, the estimator Jacobian is
    H^-1 A.T, where H=A.T A + lambda L.T L. Its sampling covariance is the
    sandwich H^-1 A.T A H^-1, not H^-1 (the latter is a Bayesian posterior
    covariance only after interpreting the penalty as a Gaussian prior).
    """
    design = np.asarray(active_design, dtype=float)
    penalty = np.asarray(active_penalty, dtype=float)
    strength = float(regularization_strength)
    scale = float(residual_variance)
    if (design.ndim != 2 or penalty.ndim != 2
            or penalty.shape[1] != design.shape[1]
            or not np.all(np.isfinite(design))
            or not np.all(np.isfinite(penalty))
            or not np.isfinite(strength) or strength < 0.0
            or not np.isfinite(scale) or scale < 0.0):
        raise ValueError("active design, penalty, regularization and residual variance must be finite and dimensionally consistent")
    information = design.T @ design
    hessian = information + strength * (penalty.T @ penalty)
    inverse = np.linalg.pinv(hessian, hermitian=True)
    covariance = inverse @ information @ inverse * scale
    covariance = 0.5 * (covariance + covariance.T)
    if not np.all(np.isfinite(covariance)):
        raise ValueError("regularized active-set measurement covariance is not finite")
    return covariance


def reconstruct_thomson_evdf(
    wavelength_nm,
    signal,
    *,
    laser_wavelength_nm,
    scattering_angle_rad,
    instrument_response_matrix,
    background_signal,
    laser_spectrum_wavelength_nm=None,
    laser_spectrum_density_per_nm=None,
    regularization_strength=None,
    velocity_grid_m_s=None,
    velocity_limit_m_s=8.0e6,
    velocity_points=241,
    signal_uncertainty=None,
    signal_covariance=None,
    background_uncertainty=None,
    background_covariance=None,
    signal_background_cross_covariance=None,
    allow_finite_window_response_loss=False,
    model_discrepancy_covariance=None,
    systematic_covariance=None,
    scattering_angle_uncertainty_rad=None,
    laser_wavelength_uncertainty_nm=None,
    laser_angle_covariance_nm_rad=0.0,
    boundary_mass_fraction_limit=0.01,
    max_iter=3000,
):
    """Reconstruct the non-negative 1-D electron-velocity marginal along q.

    The Doppler mapping uses the non-relativistic single-particle relation
    delta_omega = q dot v, with |q|/|k_i| = 2 sin(theta/2). The latent spectrum
    is convolved with the supplied measured response matrix before fitting.
    The fitted background is an explicit input. A finite-window response may
    have sub-unit column sums when calibrated probability falls outside the
    measured wavelength interval; this is accepted only with the explicit
    allow_finite_window_response_loss flag and is never renormalized.
    Regularization strength is optional: when omitted, the solver selects it
    by generalized cross-validation (GCV); a finite positive value overrides
    that selection. The result is
    shape-normalized; absolute density is not inferred by this inverse routine.

    Optional model_discrepancy_covariance and systematic_covariance are additive
    wavelength-space covariance components. Each is assumed independent of the
    measurement/background components and of the other supplied component; no
    unprovided cross-covariance is invented.

    The conditional active-set covariance of the normalized EVDF is also
    propagated by the delta method into the correlated covariance of its first
    through fourth central physical moments, including q-parallel flow, the
    directional equivalent temperature, skewness and excess kurtosis. This
    covariance remains conditional on the selected grid, response, background
    and regularization; it is not a posterior distribution.
    """
    wavelength = _finite_vector(wavelength_nm, "wavelength_nm")
    measured = _finite_vector(signal, "signal")
    background = _finite_vector(background_signal, "background_signal")
    if measured.size != wavelength.size or background.size != wavelength.size:
        raise ValueError("wavelength_nm, signal and background_signal must have equal lengths")
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError("wavelength_nm must be strictly increasing; samples are never sorted or repaired")
    if isinstance(laser_wavelength_nm, (bool, np.bool_)) or not np.isfinite(laser_wavelength_nm) or laser_wavelength_nm <= 0:
        raise ValueError("laser_wavelength_nm must be finite and positive")
    if isinstance(scattering_angle_rad, (bool, np.bool_)) or not np.isfinite(scattering_angle_rad) or not 0 < scattering_angle_rad < np.pi:
        raise ValueError("scattering_angle_rad must lie strictly between 0 and pi")
    if scattering_angle_uncertainty_rad is not None and (isinstance(scattering_angle_uncertainty_rad, (bool, np.bool_)) or not np.isfinite(scattering_angle_uncertainty_rad) or scattering_angle_uncertainty_rad < 0.0):
        raise ValueError("scattering_angle_uncertainty_rad must be None or a finite non-negative 1-sigma value")
    if scattering_angle_uncertainty_rad is not None and scattering_angle_uncertainty_rad > min(float(scattering_angle_rad), np.pi - float(scattering_angle_rad)) / 3.0:
        raise ValueError("scattering_angle_uncertainty_rad is too large for local Gaussian propagation; require 3 sigma to remain inside (0, pi) or use a bounded Monte Carlo geometry workflow")
    if laser_wavelength_uncertainty_nm is not None and (isinstance(laser_wavelength_uncertainty_nm, (bool, np.bool_)) or not np.isfinite(laser_wavelength_uncertainty_nm) or laser_wavelength_uncertainty_nm < 0.0):
        raise ValueError("laser_wavelength_uncertainty_nm must be None or a finite non-negative 1-sigma value")
    if laser_wavelength_uncertainty_nm is not None and laser_wavelength_uncertainty_nm > float(laser_wavelength_nm) / 3.0:
        raise ValueError("laser_wavelength_uncertainty_nm is too large for local Gaussian propagation; require 3 sigma to remain above zero or use a bounded Monte Carlo geometry workflow")
    if isinstance(laser_angle_covariance_nm_rad, (bool, np.bool_)) or not np.isfinite(laser_angle_covariance_nm_rad):
        raise ValueError("laser_angle_covariance_nm_rad must be finite")
    if regularization_strength is not None and (
        isinstance(regularization_strength, (bool, np.bool_))
        or not np.isfinite(regularization_strength)
        or regularization_strength <= 0
    ):
        raise ValueError("regularization_strength must be None for automatic GCV selection or a finite positive value")
    if isinstance(velocity_points, (bool, np.bool_)) or not isinstance(velocity_points, (int, np.integer)) or velocity_points < 41 or velocity_points > 2001:
        raise ValueError("velocity_points must be an integer from 41 to 2001")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or max_iter < 100:
        raise ValueError("max_iter must be an integer >= 100")
    if (isinstance(boundary_mass_fraction_limit, (bool, np.bool_))
            or not np.isfinite(boundary_mass_fraction_limit)
            or not 0.0 < float(boundary_mass_fraction_limit) < 1.0):
        raise ValueError("boundary_mass_fraction_limit must lie strictly between 0 and 1")

    if not isinstance(allow_finite_window_response_loss, (bool, np.bool_)):
        raise ValueError("allow_finite_window_response_loss must be boolean")
    response = _response_matrix(
        instrument_response_matrix,
        wavelength.size,
        allow_finite_window_loss=bool(allow_finite_window_response_loss),
    )
    if (laser_spectrum_wavelength_nm is None) != (laser_spectrum_density_per_nm is None):
        raise ValueError("Supply both laser_spectrum_wavelength_nm and laser_spectrum_density_per_nm, or neither.")
    laser_source_metadata = None
    if laser_spectrum_wavelength_nm is not None:
        from .thomson_inference import _laser_source_response
        source_operator, laser_source_metadata = _laser_source_response(
            wavelength, float(laser_wavelength_nm), laser_spectrum_wavelength_nm,
            laser_spectrum_density_per_nm,
        )
        response = response @ source_operator
    theta = float(scattering_angle_rad)
    q_over_ki = 2.0 * np.sin(theta / 2.0)
    if velocity_grid_m_s is None:
        if isinstance(velocity_limit_m_s, (bool, np.bool_)) or not np.isfinite(velocity_limit_m_s) or velocity_limit_m_s <= 0:
            raise ValueError("velocity_limit_m_s must be finite and positive")
        velocity = np.linspace(-float(velocity_limit_m_s), float(velocity_limit_m_s), int(velocity_points))
    else:
        velocity = _finite_vector(velocity_grid_m_s, "velocity_grid_m_s", minimum=41)
        if np.any(np.diff(velocity) <= 0):
            raise ValueError("velocity_grid_m_s must be strictly increasing")

    if np.max(np.abs(velocity)) >= 0.1 * _C:
        raise ValueError("The current Doppler inversion is non-relativistic and requires every represented |v_parallel| < 0.1 c; use a relativistic forward model otherwise")

    # Integrate the nodal EVDF density over velocity space with the same
    # trapezoidal measure used for normalization; physical moments of the
    # resulting piecewise-linear interpolant use exact interval quadrature.
    # Without these weights, nonuniform velocity grids solve an unweighted
    # sum of delta-lines rather than the physical integral int f(v)K(lambda|v)dv.
    forward, forward_metadata = _projected_evdf_forward_matrix(
        wavelength, velocity, response, float(laser_wavelength_nm), q_over_ki
    )

    residual_data = measured - background
    if signal_uncertainty is not None and signal_covariance is not None:
        raise ValueError("Supply signal_uncertainty or signal_covariance, not both")
    if background_uncertainty is not None and background_covariance is not None:
        raise ValueError("Supply background_uncertainty or background_covariance, not both")

    def _validated_covariance(value, name):
        matrix = np.asarray(value)
        if matrix.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numeric values")
        matrix = matrix.astype(float, copy=False)
        if matrix.shape != (measured.size, measured.size) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} must be a finite square matrix matching signal")
        covariance_scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
        if not np.allclose(
            matrix, matrix.T, rtol=1e-10, atol=1e-12 * covariance_scale
        ):
            raise ValueError(f"{name} must be symmetric")
        matrix = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(matrix)
        scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        if eigenvalues[0] < -1e-10 * scale:
            raise ValueError(f"{name} must be positive semidefinite")
        return matrix

    signal_covariance_matrix = None
    if signal_uncertainty is not None:
        sigma = _finite_vector(signal_uncertainty, "signal_uncertainty")
        if sigma.size != measured.size or np.any(sigma <= 0):
            raise ValueError("signal_uncertainty must be strictly positive and match signal")
        signal_covariance_matrix = np.diag(sigma**2)
    elif signal_covariance is not None:
        signal_covariance_matrix = _validated_covariance(signal_covariance, "signal_covariance")

    background_covariance_matrix = None
    if background_uncertainty is not None:
        background_sigma = _finite_vector(background_uncertainty, "background_uncertainty")
        if background_sigma.size != measured.size or np.any(background_sigma <= 0):
            raise ValueError("background_uncertainty must be strictly positive and match signal")
        background_covariance_matrix = np.diag(background_sigma**2)
    elif background_covariance is not None:
        background_covariance_matrix = _validated_covariance(background_covariance, "background_covariance")

    if signal_background_cross_covariance is not None:
        if signal_covariance_matrix is None or background_covariance_matrix is None:
            raise ValueError("signal_background_cross_covariance requires both signal and background uncertainty models")
        cross = np.asarray(signal_background_cross_covariance)
        if cross.dtype.kind not in "iuf" or cross.shape != (measured.size, measured.size) or not np.all(np.isfinite(cross)):
            raise ValueError("signal_background_cross_covariance must be a finite square matrix matching signal")
        cross = cross.astype(float, copy=False)
        joint_covariance = np.block([
            [signal_covariance_matrix, cross],
            [cross.T, background_covariance_matrix],
        ])
        try:
            np.linalg.cholesky(joint_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("joint signal/background covariance must be positive definite") from exc
        residual_covariance = signal_covariance_matrix + background_covariance_matrix - cross - cross.T
        uncertainty_model = "joint_signal_background_covariance"
    elif signal_covariance_matrix is not None and background_covariance_matrix is not None:
        residual_covariance = signal_covariance_matrix + background_covariance_matrix
        uncertainty_model = "independent_signal_and_background_covariance"
    elif signal_covariance_matrix is not None:
        residual_covariance = signal_covariance_matrix
        uncertainty_model = "signal_measurement_covariance_background_fixed"
    elif background_covariance_matrix is not None:
        residual_covariance = background_covariance_matrix
        uncertainty_model = "background_covariance_signal_noise_not_supplied"
    else:
        residual_covariance = None
        uncertainty_model = "not_supplied_unweighted_fit"

    discrepancy_covariance_matrix = (
        None if model_discrepancy_covariance is None else
        _validated_covariance(model_discrepancy_covariance, "model_discrepancy_covariance")
    )
    systematic_covariance_matrix = (
        None if systematic_covariance is None else
        _validated_covariance(systematic_covariance, "systematic_covariance")
    )
    additive_components = [matrix for matrix in (
        discrepancy_covariance_matrix, systematic_covariance_matrix
    ) if matrix is not None]
    if additive_components:
        additive_covariance = np.sum(additive_components, axis=0)
        residual_covariance = (
            additive_covariance if residual_covariance is None
            else residual_covariance + additive_covariance
        )
        if signal_covariance_matrix is None and background_covariance_matrix is None:
            labels = []
            if discrepancy_covariance_matrix is not None:
                labels.append("model_discrepancy")
            if systematic_covariance_matrix is not None:
                labels.append("systematic")
            uncertainty_model = "_plus_".join(labels) + "_only_weighting"
        else:
            labels = []
            if discrepancy_covariance_matrix is not None:
                labels.append("model_discrepancy")
            if systematic_covariance_matrix is not None:
                labels.append("systematic")
            uncertainty_model += "+independent_" + "_plus_".join(labels) + "_covariance"

    if residual_covariance is not None:
        try:
            chol = np.linalg.cholesky(residual_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("combined signal/background residual covariance must be positive definite") from exc
        design = np.linalg.solve(chol, forward)
        target = np.linalg.solve(chol, residual_data)
    else:
        scale = max(float(np.max(np.abs(residual_data))), np.finfo(float).tiny)
        design = forward / scale
        target = residual_data / scale

    dv = np.diff(velocity)
    spacing = float(np.min(dv))
    # Non-uniform-grid second derivative: 2/(h_left+h_right) times
    # the difference of adjacent first-derivative slopes.  This keeps the
    # Tikhonov penalty in physical (m/s)^-2 units rather than penalizing
    # changes per array index when velocity nodes are unequally spaced.
    smooth = _nonuniform_second_derivative_matrix(velocity)
    smooth_scale = np.linalg.norm(design, ord="fro") / max(np.linalg.norm(smooth, ord="fro"), np.finfo(float).tiny)
    regularization_candidates = (
        np.logspace(-8.0, 4.0, 13)
        if regularization_strength is None
        else np.asarray([float(regularization_strength)])
    )
    gcv_scores = []
    candidate_fits = []
    for candidate in regularization_candidates:
        augmented_design = np.vstack([
            design, np.sqrt(float(candidate)) * smooth_scale * smooth
        ])
        augmented_target = np.concatenate([target, np.zeros(smooth.shape[0])])
        candidate_fit = lsq_linear(
            augmented_design, augmented_target, bounds=(0.0, np.inf),
            method="trf", max_iter=int(max_iter), tol=1e-10,
        )
        if not candidate_fit.success or not np.all(np.isfinite(candidate_fit.x)):
            gcv_scores.append(float("inf"))
            candidate_fits.append(None)
            continue
        active = candidate_fit.x > max(
            float(np.max(candidate_fit.x)) * 1e-9, np.finfo(float).tiny
        )
        if not np.any(active):
            gcv_scores.append(float("inf"))
            candidate_fits.append(None)
            continue
        active_design = design[:, active]
        active_penalty = smooth[:, active] * smooth_scale
        hessian = (
            active_design.T @ active_design
            + float(candidate) * (active_penalty.T @ active_penalty)
        )
        try:
            effective_df = float(np.trace(
                np.linalg.solve(hessian, active_design.T @ active_design)
            ))
        except np.linalg.LinAlgError:
            effective_df = float("inf")
        residual_candidate = target - design @ candidate_fit.x
        rss_candidate = float(residual_candidate @ residual_candidate)
        denominator = max(float(target.size) - effective_df, 1e-9)
        gcv_scores.append(float(target.size * rss_candidate / denominator**2))
        candidate_fits.append(candidate_fit)

    if not np.any(np.isfinite(gcv_scores)):
        raise ValueError("EVDF regularization selection failed for every candidate; the measured spectrum does not constrain a stable non-negative solution")
    selected_index = int(np.argmin(gcv_scores))
    selected_regularization_strength = float(regularization_candidates[selected_index])
    fit = candidate_fits[selected_index]
    if fit is None or not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError("EVDF non-negative regularized inversion failed after GCV selection")
    coefficients = np.maximum(fit.x, 0.0)
    distribution, normalization_jacobian = _normalize_evdf_coefficients(
        coefficients, velocity
    )
    norm = float(trapezoid(distribution, velocity))
    if not np.isfinite(norm) or not np.isclose(norm, 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("EVDF inversion failed trapezoidal probability normalization")

    # Conditional active-set covariance. This is a local linear approximation
    # to the constrained inverse, conditional on the selected regularization.
    active = coefficients > max(float(np.max(coefficients)) * 1e-9, np.finfo(float).tiny)
    active_design = design[:, active]
    active_penalty = smooth[:, active] * smooth_scale
    hessian = (
        active_design.T @ active_design
        + selected_regularization_strength * (active_penalty.T @ active_penalty)
    )
    covariance_scale = 1.0
    if uncertainty_model == "not_supplied_unweighted_fit":
        active_residual = target - design @ coefficients
        covariance_scale = float(active_residual @ active_residual) / max(
            1, target.size - int(np.count_nonzero(active))
        )
    coefficient_covariance = np.zeros((velocity.size, velocity.size), dtype=float)
    try:
        active_covariance = _regularized_active_set_measurement_covariance(
            active_design, active_penalty, selected_regularization_strength,
            residual_variance=covariance_scale,
        )
        active_indices = np.flatnonzero(active)
        coefficient_covariance[np.ix_(active_indices, active_indices)] = active_covariance
        evdf_covariance = (
            normalization_jacobian @ coefficient_covariance @ normalization_jacobian.T
        )
        evdf_standard_uncertainty = np.sqrt(
            np.maximum(np.diag(evdf_covariance), 0.0)
        )
        evdf_covariance_available = bool(np.all(np.isfinite(evdf_covariance)))
    except (np.linalg.LinAlgError, FloatingPointError):
        evdf_covariance = None
        evdf_standard_uncertainty = None
        evdf_covariance_available = False

    fitted = forward @ coefficients
    residual = residual_data - fitted
    # Effective degrees of freedom for the selected fixed-active-set
    # Tikhonov estimator.  This is tr(H^-1 A.T A), not the number of
    # non-zero EVDF bins: regularization couples all active coefficients.
    try:
        effective_model_dof = float(np.trace(
            np.linalg.solve(hessian, active_design.T @ active_design)
        ))
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Could not evaluate the effective degrees of freedom of the selected EVDF inverse"
        ) from exc
    whitened_residual = target - design @ coefficients
    weighted_residual_sum_squares = float(
        whitened_residual @ whitened_residual
    )
    residual_dof = float(target.size - effective_model_dof)
    if not np.isfinite(effective_model_dof) or not np.isfinite(weighted_residual_sum_squares):
        raise ValueError("EVDF fit diagnostics are not finite")
    if effective_model_dof < 0.0 or effective_model_dof > target.size + 1e-8:
        raise ValueError("EVDF effective degrees of freedom lie outside the data-space dimension")
    # Only a supplied measurement/background/model/systematic covariance
    # makes this a statistically calibrated chi-square.  In the unweighted
    # fallback, target is merely scaled by signal amplitude and must not be
    # mislabeled as a chi-square or assigned a probability interpretation.
    fit_chi_square = (
        weighted_residual_sum_squares if residual_covariance is not None else None
    )
    reduced_fit_chi_square = (
        float(fit_chi_square / residual_dof)
        if fit_chi_square is not None and residual_dof > 0.0 else None
    )
    fit_quality = {
        "status": (
            "covariance_weighted_fit_quality"
            if residual_covariance is not None
            else "descriptive_unweighted_fit_quality"
        ),
        "residual_metric": (
            "whitened_chi_square" if residual_covariance is not None
            else "signal_scale_normalized_residual_sum_squares"
        ),
        "chi_square": fit_chi_square,
        "reduced_chi_square": reduced_fit_chi_square,
        "weighted_residual_sum_squares": weighted_residual_sum_squares,
        "whitened_residual_rms": float(
            np.sqrt(weighted_residual_sum_squares / target.size)
        ),
        "effective_model_degrees_of_freedom": effective_model_dof,
        "residual_degrees_of_freedom": residual_dof,
        "degrees_of_freedom_method": (
            "trace((A_active.T A_active + lambda L_active.T L_active)^-1 "
            "A_active.T A_active)"
        ),
        "interpretation": (
            "Reduced chi-square is conditional on the supplied complete residual covariance, "
            "selected velocity grid, active set and regularization; it is a fit diagnostic, "
            "not a universal automatic acceptance threshold."
            if residual_covariance is not None else
            "No measurement covariance was supplied. The scale-normalized residual is "
            "descriptive only; chi-square, reduced chi-square and statistical acceptance "
            "probabilities are intentionally withheld."
        ),
    }
    integral = lambda values: float(trapezoid(values, velocity))
    selected_moments = _piecewise_linear_evdf_moments(velocity, distribution)
    mean_v = selected_moments["mean"]
    variance = selected_moments["variance"]
    sigma_v = selected_moments["sigma"]
    central_third_moment = selected_moments["third"]
    central_fourth_moment = selected_moments["fourth"]
    skewness = selected_moments["skewness"]
    excess_kurtosis = selected_moments["excess_kurtosis"]

    # Quantify how the inferred velocity marginal changes across the same
    # regularization candidates used by GCV. This is a numerical sensitivity
    # diagnostic, not an additional physical model or uncertainty interval.
    regularization_sensitivity_candidates = []
    regularization_candidate_distributions = []
    regularization_candidate_physical_moments = []
    regularization_candidate_extended_physical_moments = []
    for candidate, candidate_score, candidate_fit in zip(
        regularization_candidates, gcv_scores, candidate_fits
    ):
        if candidate_fit is None:
            continue
        candidate_coefficients = np.maximum(
            np.asarray(candidate_fit.x, dtype=float), 0.0
        )
        try:
            candidate_distribution, _ = _normalize_evdf_coefficients(
                candidate_coefficients, velocity
            )
        except ValueError:
            continue
        try:
            candidate_moments = _piecewise_linear_evdf_moments(
                velocity, candidate_distribution
            )
        except ValueError:
            continue
        candidate_mean = candidate_moments["mean"]
        candidate_variance = candidate_moments["variance"]
        candidate_sigma = candidate_moments["sigma"]
        candidate_central_third = candidate_moments["third"]
        candidate_central_fourth = candidate_moments["fourth"]
        candidate_skewness = candidate_moments["skewness"]
        candidate_excess_kurtosis = candidate_moments["excess_kurtosis"]
        candidate_extended_moments = _piecewise_linear_evdf_moments_through_sixth(
            velocity, candidate_distribution
        )
        regularization_candidate_extended_physical_moments.append([
            float(candidate_extended_moments["mean"]),
            float(candidate_extended_moments["variance"]),
            float(candidate_extended_moments["sigma"]),
            float(9.1093837139e-31 * candidate_extended_moments["variance"] / 1.602176634e-19),
            float(candidate_extended_moments["third"]),
            float(candidate_extended_moments["fourth"]),
            float(candidate_extended_moments["fifth"]),
            float(candidate_extended_moments["sixth"]),
            float(candidate_extended_moments["skewness"]),
            float(candidate_extended_moments["excess_kurtosis"]),
            float(candidate_extended_moments["standardized_fifth"]),
            float(candidate_extended_moments["standardized_sixth"]),
            float(candidate_extended_moments["standardized_sixth_cumulant"]),
        ])
        regularization_candidate_distributions.append(candidate_distribution.copy())
        candidate_temperature_eV = (
            9.1093837139e-31 * candidate_variance / 1.602176634e-19
        )
        regularization_candidate_physical_moments.append([
            float(candidate_mean),
            float(candidate_variance),
            float(candidate_sigma),
            float(candidate_temperature_eV),
            float(candidate_central_third),
            float(candidate_central_fourth),
            float(candidate_skewness),
            float(candidate_excess_kurtosis),
        ])
        regularization_sensitivity_candidates.append({
            "regularization_strength": float(candidate),
            "gcv_score": (
                float(candidate_score) if np.isfinite(candidate_score) else None
            ),
            "mean_velocity_parallel_m_s": float(candidate_mean),
            "velocity_parallel_standard_deviation_m_s": candidate_sigma,
            "central_third_velocity_moment_m3_s3": float(candidate_central_third),
            "central_fourth_velocity_moment_m4_s4": float(candidate_central_fourth),
            "skewness": float(candidate_skewness),
            "excess_kurtosis": float(candidate_excess_kurtosis),
            "total_variation_distance_from_selected": float(
                0.5 * trapezoid(
                    np.abs(candidate_distribution - distribution), velocity
                )
            ),
        })
    sensitivity_metrics = (
        "mean_velocity_parallel_m_s",
        "velocity_parallel_standard_deviation_m_s",
        "central_third_velocity_moment_m3_s3",
        "central_fourth_velocity_moment_m4_s4",
        "skewness",
        "excess_kurtosis",
        "total_variation_distance_from_selected",
    )
    regularization_sensitivity = {
        "status": (
            "assessed_over_gcv_candidate_grid"
            if regularization_strength is None
            else "single_explicit_regularization_value"
        ),
        "candidate_count": len(regularization_sensitivity_candidates),
        "selected_regularization_strength": selected_regularization_strength,
        "candidate_results": regularization_sensitivity_candidates,
        "ranges": {
            key: (
                {
                    "minimum": float(min(item[key] for item in regularization_sensitivity_candidates)),
                    "maximum": float(max(item[key] for item in regularization_sensitivity_candidates)),
                }
                if regularization_sensitivity_candidates else None
            )
            for key in sensitivity_metrics
        },
        "interpretation": (
            "Candidate-to-candidate numerical variation on the declared GCV grid; "
            "not a measurement uncertainty, posterior interval, or experimental validation."
        ),
    }
    # Keep regularization-choice spread separate from the conditional
    # measurement/background covariance.  GCV candidates are a sensitivity
    # ensemble, not posterior samples and not a frequentist confidence set.
    regularization_selection_uncertainty = {
        "status": (
            "candidate_spread_available"
            if len(regularization_candidate_distributions) > 1
            else "single_candidate_no_selection_spread"
            if regularization_candidate_distributions
            else "unavailable_no_valid_candidate"
        ),
        "candidate_count": len(regularization_candidate_distributions),
        "standard_spread_s_per_m": None,
        "covariance_s2_per_m2": None,
        "lower_envelope_s_per_m": None,
        "upper_envelope_s_per_m": None,
        "physical_moment_order": [
            "mean_velocity_parallel_m_s",
            "velocity_parallel_variance_m2_s2",
            "velocity_parallel_standard_deviation_m_s",
            "directional_equivalent_temperature_eV",
            "central_third_velocity_moment_m3_s3",
            "central_fourth_velocity_moment_m4_s4",
            "skewness",
            "excess_kurtosis",
        ],
        "physical_moment_candidate_values": None,
        "physical_moment_covariance_from_regularization_choice": None,
        "physical_moment_standard_spread_from_regularization_choice": None,
        "interpretation": (
            "Across-candidate numerical spread from the declared GCV grid; "
            "separate from measurement/background covariance and not a "
            "posterior or frequentist confidence interval. Physical-moment "
            "spread is propagated through the same velocity quadrature."
        ),
    }
    if regularization_candidate_distributions:
        candidate_stack = np.vstack(regularization_candidate_distributions)
        regularization_selection_uncertainty["lower_envelope_s_per_m"] = np.min(
            candidate_stack, axis=0
        )
        regularization_selection_uncertainty["upper_envelope_s_per_m"] = np.max(
            candidate_stack, axis=0
        )
        if candidate_stack.shape[0] > 1:
            regularization_selection_uncertainty[
                "standard_spread_s_per_m"
            ] = np.std(candidate_stack, axis=0, ddof=1)
            selection_covariance = np.cov(candidate_stack, rowvar=False, ddof=1)
            regularization_selection_uncertainty[
                "covariance_s2_per_m2"
            ] = 0.5 * (selection_covariance + selection_covariance.T)

            # Propagate the GCV candidate ensemble through the same physical
            # velocity-moment definitions used by the selected EVDF. This is
            # a separate regularization-choice spread, never added to the
            # conditional measurement covariance or labelled as a confidence
            # interval.
            moment_stack = np.asarray(
                regularization_candidate_physical_moments, dtype=float
            )
            if (moment_stack.ndim == 2 and moment_stack.shape[0] > 1
                    and moment_stack.shape[1] == 8
                    and np.all(np.isfinite(moment_stack))):
                moment_covariance_from_choice = np.cov(
                    moment_stack, rowvar=False, ddof=1
                )
                moment_covariance_from_choice = 0.5 * (
                    moment_covariance_from_choice
                    + moment_covariance_from_choice.T
                )
                regularization_selection_uncertainty[
                    "physical_moment_candidate_values"
                ] = moment_stack
                regularization_selection_uncertainty[
                    "physical_moment_covariance_from_regularization_choice"
                ] = moment_covariance_from_choice
                regularization_selection_uncertainty[
                    "physical_moment_standard_spread_from_regularization_choice"
                ] = np.sqrt(np.maximum(
                    np.diag(moment_covariance_from_choice), 0.0
                ))



    extended_candidate_moment_stack = np.asarray(
        regularization_candidate_extended_physical_moments, dtype=float
    )
    extended_regularization_moment_covariance = None
    extended_regularization_moment_standard_spread = None
    if (extended_candidate_moment_stack.ndim == 2
            and extended_candidate_moment_stack.shape[0] > 1
            and extended_candidate_moment_stack.shape[1] == 13
            and np.all(np.isfinite(extended_candidate_moment_stack))):
        extended_regularization_moment_covariance = np.cov(
            extended_candidate_moment_stack, rowvar=False, ddof=1
        )
        extended_regularization_moment_covariance = 0.5 * (
            extended_regularization_moment_covariance
            + extended_regularization_moment_covariance.T
        )
        extended_regularization_moment_standard_spread = np.sqrt(
            np.maximum(np.diag(extended_regularization_moment_covariance), 0.0)
        )
    regularization_selection_uncertainty[
        "extended_physical_moment_order"
    ] = list(_piecewise_linear_evdf_moments_through_sixth(
        velocity, distribution
    )["moment_order"])
    regularization_selection_uncertainty[
        "extended_physical_moment_candidate_values"
    ] = (extended_candidate_moment_stack if extended_candidate_moment_stack.ndim == 2
         and extended_candidate_moment_stack.shape[1] == 13 else None)
    regularization_selection_uncertainty[
        "extended_physical_moment_covariance_from_regularization_choice"
    ] = extended_regularization_moment_covariance
    regularization_selection_uncertainty[
        "extended_physical_moment_standard_spread_from_regularization_choice"
    ] = extended_regularization_moment_standard_spread

    electron_mass = 9.1093837139e-31
    elementary_charge = 1.602176634e-19
    # For a one-dimensional projected marginal, m_e Var(v_q) is the
    # directional kinetic energy in joules. Divide by e to express eV;
    # Boltzmann's constant is not part of this eV conversion.
    directional_temperature_ev = electron_mass * variance / elementary_charge

    # Propagate normalized-EVDF covariance through the exact piecewise-linear
    # moment functionals; do not treat nodal values as independent point estimates.
    moment_covariance = None
    moment_standard_uncertainty = None
    moment_covariance_order = [
        "mean_velocity_parallel_m_s",
        "velocity_parallel_variance_m2_s2",
        "velocity_parallel_standard_deviation_m_s",
        "directional_equivalent_temperature_eV",
        "central_third_velocity_moment_m3_s3",
        "central_fourth_velocity_moment_m4_s4",
        "skewness",
        "excess_kurtosis",
    ]
    if evdf_covariance_available:
        # The exact piecewise-linear quadrature defines both moments and errors.
        moment_jacobian = selected_moments["moment_jacobian"]
        moment_covariance = moment_jacobian @ evdf_covariance @ moment_jacobian.T
        moment_covariance = 0.5 * (moment_covariance + moment_covariance.T)
        if not np.all(np.isfinite(moment_covariance)):
            moment_covariance = None
        else:
            moment_standard_uncertainty = {
                name: float(np.sqrt(max(float(moment_covariance[i, i]), 0.0)))
                for i, name in enumerate(moment_covariance_order)
            }

    # First-order propagation of the joint laser-wavelength/scattering-angle
    # calibration covariance through the finite-volume inverse. Differentiate
    # the physical forward operator, then the constrained normal equations:
    # H dx/dg = -[(dA/dg)^T r + A^T(dA/dg)x].
    laser_sigma = 0.0 if laser_wavelength_uncertainty_nm is None else float(laser_wavelength_uncertainty_nm)
    angle_sigma = 0.0 if scattering_angle_uncertainty_rad is None else float(scattering_angle_uncertainty_rad)
    geometry_input_covariance = np.array([[laser_sigma**2, float(laser_angle_covariance_nm_rad)],
                                          [float(laser_angle_covariance_nm_rad), angle_sigma**2]], dtype=float)
    geometry_eigenvalues = np.linalg.eigvalsh(geometry_input_covariance)
    geometry_scale = max(float(np.max(np.abs(geometry_eigenvalues))), np.finfo(float).tiny)
    if geometry_eigenvalues[0] < -1e-12 * geometry_scale:
        raise ValueError('joint laser-wavelength/scattering-angle calibration covariance must be positive semidefinite; require |covariance| <= sigma_laser * sigma_angle')
    geometry_evdf_covariance = None
    geometry_moment_covariance = None
    evdf_covariance_including_geometry = None
    moment_covariance_including_geometry = None
    evdf_scattering_angle_sensitivity = None
    evdf_laser_wavelength_sensitivity = None
    geometry_sensitivity_matrix = None
    if np.any(geometry_input_covariance != 0.0):
        theta = float(scattering_angle_rad)
        laser = float(laser_wavelength_nm)
        def _implicit_geometry_sensitivity(forward_derivative):
            if residual_covariance is not None:
                design_derivative = np.linalg.solve(chol, forward_derivative)
            else:
                scale = max(float(np.max(np.abs(residual_data))), np.finfo(float).tiny)
                design_derivative = forward_derivative / scale
            active_coefficients = coefficients[active]
            fit_residual_whitened = design @ coefficients - target
            active_derivative = design_derivative[:, active]
            normal_derivative = (active_derivative.T @ fit_residual_whitened
                                 + active_design.T @ (active_derivative @ active_coefficients))
            coefficient_derivative = np.zeros_like(coefficients)
            coefficient_derivative[active] = -np.linalg.pinv(hessian, hermitian=True) @ normal_derivative
            return normalization_jacobian @ coefficient_derivative
        if laser_sigma > 0.0:
            step = min(1.0e-6 * laser, 0.25 * laser)
            plus, _ = _projected_evdf_forward_matrix(wavelength, velocity, response, laser + step, 2.0*np.sin(theta/2.0))
            minus, _ = _projected_evdf_forward_matrix(wavelength, velocity, response, laser - step, 2.0*np.sin(theta/2.0))
            evdf_laser_wavelength_sensitivity = _implicit_geometry_sensitivity((plus-minus)/(2.0*step))
        if angle_sigma > 0.0:
            step = min(1.0e-5, 0.25 * min(theta, np.pi-theta))
            plus, _ = _projected_evdf_forward_matrix(wavelength, velocity, response, laser, 2.0*np.sin((theta+step)/2.0))
            minus, _ = _projected_evdf_forward_matrix(wavelength, velocity, response, laser, 2.0*np.sin((theta-step)/2.0))
            evdf_scattering_angle_sensitivity = _implicit_geometry_sensitivity((plus-minus)/(2.0*step))
        geometry_sensitivity_matrix = np.column_stack((
            np.zeros_like(distribution) if evdf_laser_wavelength_sensitivity is None else evdf_laser_wavelength_sensitivity,
            np.zeros_like(distribution) if evdf_scattering_angle_sensitivity is None else evdf_scattering_angle_sensitivity,
        ))
        geometry_evdf_covariance = geometry_sensitivity_matrix @ geometry_input_covariance @ geometry_sensitivity_matrix.T
        geometry_evdf_covariance = 0.5*(geometry_evdf_covariance + geometry_evdf_covariance.T)
        if evdf_covariance_available:
            evdf_covariance_including_geometry = evdf_covariance + geometry_evdf_covariance
            evdf_covariance_including_geometry = 0.5*(evdf_covariance_including_geometry + evdf_covariance_including_geometry.T)
        if evdf_covariance_available and moment_covariance is not None:
            moment_geometry_sensitivity = moment_jacobian @ geometry_sensitivity_matrix
            geometry_moment_covariance = moment_geometry_sensitivity @ geometry_input_covariance @ moment_geometry_sensitivity.T
            geometry_moment_covariance = 0.5*(geometry_moment_covariance + geometry_moment_covariance.T)
            moment_covariance_including_geometry = moment_covariance + geometry_moment_covariance
            moment_covariance_including_geometry = 0.5*(moment_covariance_including_geometry + moment_covariance_including_geometry.T)
    # Extended closure: retain the legacy first-through-fourth moment contract
    # above, while independently exposing exact fifth/sixth central moments and
    # standardized cumulants from the same piecewise-linear EVDF interpolant.
    selected_moments_through_sixth = _piecewise_linear_evdf_moments_through_sixth(
        velocity, distribution
    )
    extended_moment_order = list(selected_moments_through_sixth["moment_order"])
    extended_moment_jacobian = selected_moments_through_sixth["moment_jacobian"]
    extended_moment_covariance = None
    extended_moment_standard_uncertainty = None
    extended_geometry_moment_covariance = None
    extended_moment_covariance_including_geometry = None
    if evdf_covariance_available:
        extended_moment_covariance = (
            extended_moment_jacobian @ evdf_covariance @ extended_moment_jacobian.T
        )
        extended_moment_covariance = 0.5 * (
            extended_moment_covariance + extended_moment_covariance.T
        )
        if np.all(np.isfinite(extended_moment_covariance)):
            extended_moment_standard_uncertainty = {
                name: float(np.sqrt(max(float(extended_moment_covariance[i, i]), 0.0)))
                for i, name in enumerate(extended_moment_order)
            }
        else:
            extended_moment_covariance = None
    if geometry_sensitivity_matrix is not None:
        extended_geometry_jacobian = extended_moment_jacobian @ geometry_sensitivity_matrix
        extended_geometry_moment_covariance = (
            extended_geometry_jacobian @ geometry_input_covariance
            @ extended_geometry_jacobian.T
        )
        extended_geometry_moment_covariance = 0.5 * (
            extended_geometry_moment_covariance + extended_geometry_moment_covariance.T
        )
        if extended_moment_covariance is not None:
            extended_moment_covariance_including_geometry = (
                extended_moment_covariance + extended_geometry_moment_covariance
            )
            extended_moment_covariance_including_geometry = 0.5 * (
                extended_moment_covariance_including_geometry
                + extended_moment_covariance_including_geometry.T
            )

    singular_values = np.linalg.svd(design, compute_uv=False)
    threshold = np.finfo(float).eps * max(design.shape) * singular_values[0]
    numerical_rank = int(np.count_nonzero(singular_values > threshold))
    condition = float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 0 else None

    # Compare three compact projected-marginal families against the same
    # measured-spectrum forward operator. These are candidate models, not
    # assumptions imposed on the non-parametric reconstruction.
    def projected_pdf(model_name, parameters):
        mean = float(parameters[0])
        scale = float(parameters[1])
        z = (velocity - mean) / scale
        if model_name == "maxwellian":
            raw_pdf = np.exp(-0.5 * z**2)
        elif model_name == "kappa_student_t":
            nu = float(parameters[2])
            raw_pdf = (1.0 + z**2 / nu) ** (-(nu + 1.0) / 2.0)
        else:
            exponent = float(parameters[2])
            raw_pdf = np.exp(-np.abs(z) ** exponent)
        area_pdf = float(trapezoid(raw_pdf, velocity))
        if not np.isfinite(area_pdf) or area_pdf <= 0:
            return np.zeros_like(velocity)
        return raw_pdf / area_pdf

    parametric_comparison = {}
    for model_name in ("maxwellian", "kappa_student_t", "super_gaussian"):
        if model_name == "maxwellian":
            initial = [float(np.max(np.abs(target))), mean_v, max(sigma_v, spacing)]
            lower_bounds = [0.0, float(velocity[0]), spacing]
            upper_bounds = [np.inf, float(velocity[-1]), float(velocity[-1]-velocity[0])]
        elif model_name == "kappa_student_t":
            initial = [float(np.max(np.abs(target))), mean_v, max(sigma_v, spacing), 5.0]
            # The projected Student-t variance exists for nu > 2. Do not
            # impose an arbitrary finite upper limit on the physical tail
            # parameter; only enforce the distribution's mathematical domain.
            lower_bounds = [0.0, float(velocity[0]), spacing, np.nextafter(2.0, np.inf)]
            upper_bounds = [np.inf, float(velocity[-1]), float(velocity[-1]-velocity[0]), np.inf]
        else:
            initial = [float(np.max(np.abs(target))), mean_v, max(sigma_v, spacing), 2.0]
            # exp(-|z|**p) is normalizable for every p > 0. The previous
            # [1.2, 8] interval was an undocumented researcher-independent
            # restriction and is therefore not part of the inference contract.
            lower_bounds = [0.0, float(velocity[0]), spacing, np.nextafter(0.0, np.inf)]
            upper_bounds = [np.inf, float(velocity[-1]), float(velocity[-1]-velocity[0]), np.inf]

        def model_residual(parameters):
            pdf = projected_pdf(model_name, parameters[1:])
            quadrature = np.empty_like(velocity)
            quadrature[0] = 0.5 * (velocity[1] - velocity[0])
            quadrature[-1] = 0.5 * (velocity[-1] - velocity[-2])
            quadrature[1:-1] = 0.5 * (velocity[2:] - velocity[:-2])
            probability = pdf * quadrature
            probability /= max(float(np.sum(probability)), np.finfo(float).tiny)
            return design @ (probability * parameters[0]) - target

        try:
            model_fit = least_squares(
                model_residual, initial, bounds=(lower_bounds, upper_bounds),
                max_nfev=4000, xtol=1e-10, ftol=1e-10, gtol=1e-10,
            )
            if not model_fit.success or not np.all(np.isfinite(model_fit.x)):
                parametric_comparison[model_name] = {
                    "success": False,
                    "message": str(model_fit.message),
                    "weighted_residual_sum_squares": None,
                    "aic": None,
                    "bic": None,
                    "parameter_covariance": None,
                    "parameter_standard_uncertainty": None,
                    "parameter_one_sigma_intervals": None,
                    "parameter_uncertainty_status": "unavailable_optimizer_not_converged",
                    "uncertainty_intervals": None,
                }
                continue
            model_resid = model_residual(model_fit.x)
            rss = float(model_resid @ model_resid)
            sample_count = int(target.size)
            parameter_count = int(model_fit.x.size)
            safe_rss = max(rss, np.finfo(float).tiny)
            # With supplied, correctly whitened measurement errors, the
            # Gaussian -2 log-likelihood is chi-square plus a parameter-
            # independent constant. The n*log(RSS/n) form is appropriate
            # only when a common residual variance is estimated from data.
            if uncertainty_model == "not_supplied_unweighted_fit":
                aic = float(sample_count * np.log(safe_rss / sample_count) + 2 * parameter_count)
                bic = float(sample_count * np.log(safe_rss / sample_count) + parameter_count * np.log(sample_count))
                information_criterion_likelihood = "unknown_common_residual_variance_estimated_from_unweighted_residuals"
            else:
                aic = float(rss + 2 * parameter_count)
                bic = float(rss + parameter_count * np.log(sample_count))
                information_criterion_likelihood = "known_measurement_covariance_gaussian_likelihood_up_to_parameter_independent_constant"
            # Local parameter covariance for each candidate model. The residual
            # vector is already whitened when a measurement uncertainty/covariance
            # was supplied; otherwise its residual variance provides only a
            # residual-scaled, non-measurement-calibrated estimate.
            jacobian = np.asarray(model_fit.jac, dtype=float)
            jacobian_rank = int(np.linalg.matrix_rank(jacobian))
            parameter_covariance = None
            parameter_standard_uncertainty = None
            parameter_one_sigma_intervals = None
            parameter_uncertainty_status = "unavailable_rank_deficient_jacobian"
            if jacobian_rank == parameter_count and np.all(np.isfinite(jacobian)):
                try:
                    parameter_covariance = np.linalg.pinv(
                        jacobian.T @ jacobian, hermitian=True
                    )
                    if uncertainty_model == "not_supplied_unweighted_fit":
                        parameter_covariance *= rss / max(1, sample_count - parameter_count)
                    diagonal = np.maximum(np.diag(parameter_covariance), 0.0)
                    parameter_standard_uncertainty = np.sqrt(diagonal)
                    parameter_names = [
                        "amplitude_scaled", "mean_velocity_parallel_m_s",
                        "scale_velocity_m_s",
                    ]
                    if model_name == "kappa_student_t":
                        parameter_names.append("kappa_degrees_of_freedom")
                    elif model_name == "super_gaussian":
                        parameter_names.append("super_gaussian_exponent")
                    intervals = {}
                    boundary_limited = []
                    for index, name in enumerate(parameter_names):
                        value = float(model_fit.x[index])
                        sigma_value = float(parameter_standard_uncertainty[index])
                        lower_gap = value - float(lower_bounds[index])
                        upper_gap = (
                            float(upper_bounds[index]) - value
                            if np.isfinite(upper_bounds[index]) else np.inf
                        )
                        tolerance = 1e-7 * max(1.0, abs(value))
                        if lower_gap <= tolerance or upper_gap <= tolerance:
                            intervals[name] = None
                            boundary_limited.append(name)
                        else:
                            intervals[name] = [value - sigma_value, value + sigma_value]
                    parameter_one_sigma_intervals = intervals
                    parameter_uncertainty_status = (
                        "boundary_limited_for_some_parameters"
                        if boundary_limited else "conditional_local_gaussian_covariance"
                    )
                except (np.linalg.LinAlgError, FloatingPointError):
                    parameter_covariance = None
                    parameter_standard_uncertainty = None
                    parameter_one_sigma_intervals = None
                    parameter_uncertainty_status = "unavailable_covariance_factorization"
            parametric_comparison[model_name] = {
                "parameters": {
                    "amplitude_scaled": float(model_fit.x[0]),
                    "mean_velocity_parallel_m_s": float(model_fit.x[1]),
                    "scale_velocity_m_s": float(model_fit.x[2]),
                    **({"kappa_degrees_of_freedom": float(model_fit.x[3])} if model_name == "kappa_student_t" else {}),
                    **({"super_gaussian_exponent": float(model_fit.x[3])} if model_name == "super_gaussian" else {}),
                },
                "weighted_residual_sum_squares": rss,
                "aic": aic,
                "bic": bic,
                "information_criterion_likelihood": information_criterion_likelihood,
                "success": True,
                "message": str(model_fit.message),
                "parameter_covariance": parameter_covariance,
                "parameter_standard_uncertainty": parameter_standard_uncertainty,
                "parameter_one_sigma_intervals": parameter_one_sigma_intervals,
                "parameter_uncertainty_status": parameter_uncertainty_status,
                "parameter_covariance_interpretation": (
                    "Local linearized covariance conditional on the selected projected-marginal model, "
                    "velocity grid, measured response, background and residual/noise representation. "
                    "It excludes model discrepancy and unprovided systematic uncertainty."
                ),
                "uncertainty_intervals": parameter_one_sigma_intervals,
            }
        except (ValueError, FloatingPointError) as exc:
            parametric_comparison[model_name] = {
                "success": False, "message": str(exc),
                "weighted_residual_sum_squares": None, "aic": None, "bic": None,
                "uncertainty_intervals": None,
            }

    # Model-selection uncertainty: average the candidate projected marginals
    # using normalized Akaike relative support. These weights quantify support
    # only within the declared candidate set and likelihood; they are not
    # posterior probabilities and do not include models absent from that set.
    eligible_models = {
        name: item for name, item in parametric_comparison.items()
        if item.get("success") is True
        and item.get("aic") is not None
        and np.isfinite(item.get("aic"))
        and isinstance(item.get("parameters"), dict)
    }
    model_selection_uncertainty = {
        "status": "unavailable_no_converged_candidate_models",
        "candidate_set": ["maxwellian", "kappa_student_t", "super_gaussian"],
        "weights": {},
        "delta_aic": {},
        "model_averaged": None,
        "interpretation": (
            "Akaike relative support within the explicitly fitted candidate set; "
            "not Bayesian posterior model probability and not evidence for models "
            "outside the candidate set."
        ),
    }
    weights = {}
    if eligible_models:
        minimum_aic = min(float(item["aic"]) for item in eligible_models.values())
        relative_likelihoods = {
            name: float(np.exp(-0.5 * (float(item["aic"]) - minimum_aic)))
            for name, item in eligible_models.items()
        }
        likelihood_sum = float(sum(relative_likelihoods.values()))
        weights = {
            name: value / likelihood_sum
            for name, value in relative_likelihoods.items()
        }
        def _model_average(parameter_index, parameter_name):
            values = {
                name: float(item["parameters"][parameter_name])
                for name, item in eligible_models.items()
                if parameter_name in item["parameters"]
                and np.isfinite(item["parameters"][parameter_name])
            }
            active_weights = {name: weights[name] for name in values}
            normalization = float(sum(active_weights.values()))
            if not values or normalization <= 0.0:
                return None
            active_weights = {
                name: value / normalization for name, value in active_weights.items()
            }
            mean_value = float(sum(active_weights[name] * values[name] for name in values))
            between_variance = float(sum(
                active_weights[name] * (values[name] - mean_value) ** 2
                for name in values
            ))
            within_variance = 0.0
            within_available = True
            for name in values:
                covariance = eligible_models[name].get("parameter_covariance")
                if covariance is None:
                    within_available = False
                    break
                covariance = np.asarray(covariance, dtype=float)
                if (covariance.ndim != 2 or covariance.shape[0] <= parameter_index
                        or covariance.shape[1] <= parameter_index
                        or not np.isfinite(covariance[parameter_index, parameter_index])
                        or covariance[parameter_index, parameter_index] < 0.0):
                    within_available = False
                    break
                within_variance += active_weights[name] * float(
                    covariance[parameter_index, parameter_index]
                )
            total_variance = between_variance + within_variance if within_available else None
            return {
                "mean": mean_value,
                "between_model_standard_uncertainty": float(np.sqrt(max(between_variance, 0.0))),
                "within_model_standard_uncertainty": (
                    float(np.sqrt(max(within_variance, 0.0))) if within_available else None
                ),
                "total_model_averaged_standard_uncertainty": (
                    float(np.sqrt(max(total_variance, 0.0)))
                    if total_variance is not None else None
                ),
                "within_model_covariance_available": within_available,
                "candidate_count": len(values),
            }
        model_selection_uncertainty = {
            "status": "akaike_weighted_model_uncertainty",
            "candidate_set": ["maxwellian", "kappa_student_t", "super_gaussian"],
            "weights": weights,
            "delta_aic": {
                name: float(item["aic"] - minimum_aic)
                for name, item in eligible_models.items()
            },
            "model_averaged": {
                "mean_velocity_parallel_m_s": _model_average(
                    1, "mean_velocity_parallel_m_s"
                ),
                "scale_velocity_m_s": _model_average(2, "scale_velocity_m_s"),
            },
            "interpretation": (
                "Between-model spread is added to weighted within-model local "
                "covariance where every contributing covariance is available. "
                "Akaike weights are relative support conditional on this candidate "
                "set and likelihood, not Bayesian posterior probabilities; the "
                "result does not cover unmodeled EVDF families or regularization "
                "selection uncertainty."
            ),
        }

    # Carry model-selection uncertainty from scalar fit parameters into the
    # *entire reconstructed velocity marginal*.  Each candidate is first
    # normalized on the same finite velocity grid; Akaike weights then
    # define a model-averaged density.  The between-model covariance is
    # distinct from conditional within-model covariance and is never
    # labelled as measurement noise or a posterior probability.
    candidate_pdfs = {}
    candidate_pdf_covariances = {}
    within_pdf_covariance_complete = True
    for candidate_name, candidate in eligible_models.items():
        candidate_parameters = candidate["parameters"]
        shape_parameters = [candidate_parameters["mean_velocity_parallel_m_s"],
                            candidate_parameters["scale_velocity_m_s"]]
        if candidate_name == "kappa_student_t":
            shape_parameters.append(candidate_parameters["kappa_degrees_of_freedom"])
        elif candidate_name == "super_gaussian":
            shape_parameters.append(candidate_parameters["super_gaussian_exponent"])
        shape_parameters = np.asarray(shape_parameters, dtype=float)
        candidate_pdf = np.asarray(projected_pdf(candidate_name, shape_parameters), dtype=float)
        candidate_area = float(trapezoid(candidate_pdf, velocity))
        if (candidate_pdf.shape != velocity.shape or not np.all(np.isfinite(candidate_pdf))
                or np.any(candidate_pdf < 0.0) or not np.isfinite(candidate_area)
                or candidate_area <= 0.0):
            within_pdf_covariance_complete = False
            continue
        candidate_pdfs[candidate_name] = candidate_pdf / candidate_area

        raw_parameter_covariance = candidate.get("parameter_covariance")
        if raw_parameter_covariance is None:
            within_pdf_covariance_complete = False
            continue
        raw_parameter_covariance = np.asarray(raw_parameter_covariance, dtype=float)
        if (raw_parameter_covariance.ndim != 2
                or raw_parameter_covariance.shape[0] != shape_parameters.size + 1
                or raw_parameter_covariance.shape[1] != shape_parameters.size + 1
                or not np.all(np.isfinite(raw_parameter_covariance))):
            within_pdf_covariance_complete = False
            continue
        shape_covariance = raw_parameter_covariance[1:, 1:]
        jacobian_pdf = np.empty((velocity.size, shape_parameters.size), dtype=float)
        for parameter_index, parameter_value in enumerate(shape_parameters):
            step = np.cbrt(np.finfo(float).eps) * max(abs(float(parameter_value)), 1.0)
            plus = shape_parameters.copy()
            minus = shape_parameters.copy()
            plus[parameter_index] += step
            minus[parameter_index] -= step
            # Respect the open physical domains of the Student-t degrees
            # of freedom and generalized-Gaussian exponent.
            lower_domain = (2.0 if candidate_name == "kappa_student_t" and parameter_index == 2
                            else 0.0 if candidate_name == "super_gaussian" and parameter_index == 2
                            else -np.inf)
            if minus[parameter_index] <= lower_domain:
                plus_pdf = projected_pdf(candidate_name, plus)
                base_pdf = candidate_pdfs[candidate_name]
                jacobian_pdf[:, parameter_index] = (plus_pdf - base_pdf) / step
            else:
                plus_pdf = projected_pdf(candidate_name, plus)
                minus_pdf = projected_pdf(candidate_name, minus)
                jacobian_pdf[:, parameter_index] = (plus_pdf - minus_pdf) / (2.0 * step)
        within_covariance = jacobian_pdf @ shape_covariance @ jacobian_pdf.T
        within_covariance = 0.5 * (within_covariance + within_covariance.T)
        if not np.all(np.isfinite(within_covariance)):
            within_pdf_covariance_complete = False
        else:
            candidate_pdf_covariances[candidate_name] = within_covariance

    active_pdf_names = [name for name in candidate_pdfs if name in weights]
    active_pdf_weight_sum = float(sum(weights[name] for name in active_pdf_names))
    if active_pdf_names and active_pdf_weight_sum > 0.0:
        normalized_pdf_weights = {
            name: float(weights[name] / active_pdf_weight_sum)
            for name in active_pdf_names
        }
        model_averaged_pdf = sum(
            normalized_pdf_weights[name] * candidate_pdfs[name]
            for name in active_pdf_names
        )
        between_model_covariance = np.zeros((velocity.size, velocity.size), dtype=float)
        for name in active_pdf_names:
            delta_pdf = candidate_pdfs[name] - model_averaged_pdf
            between_model_covariance += normalized_pdf_weights[name] * np.outer(delta_pdf, delta_pdf)
        model_selection_uncertainty.update({
            "projected_evdf_velocity_grid_m_s": velocity.copy(),
            "model_averaged_projected_evdf_s_per_m": model_averaged_pdf,
            "between_model_projected_evdf_standard_spread_s_per_m": np.sqrt(
                np.maximum(np.diag(between_model_covariance), 0.0)
            ),
            "between_model_projected_evdf_covariance_s2_per_m2": between_model_covariance,
            "projected_evdf_candidate_weights": normalized_pdf_weights,
            "projected_evdf_covariance_order": "velocity_grid_row_major",
            "projected_evdf_model_averaging_equations": {
                "akaike_weight": "w_m=exp[-0.5*(AIC_m-AIC_min)]/sum_j(exp[-0.5*(AIC_j-AIC_min)])",
                "model_averaged_evdf": "f_bar(v)=sum_m(w_m*f_m(v))",
                "total_covariance": "C_bar(v,v')=sum_m(w_m*[C_m(v,v')+(f_m(v)-f_bar(v))*(f_m(v')-f_bar(v'))])",
                "scope": "conditional on the declared candidate families, common velocity grid, likelihood and supplied covariance",
            },
            "within_model_projected_evdf_covariance_available": bool(
                within_pdf_covariance_complete
                and all(name in candidate_pdf_covariances for name in active_pdf_names)
            ),
            "projected_evdf_uncertainty_interpretation": (
                "Akaike-weighted mixture of the fitted Maxwellian, projected Student-t Kappa, "
                "and generalized-Gaussian candidate marginals on a common velocity grid. "
                "Between-model covariance is a candidate-set sensitivity measure, not a "
                "posterior EVDF covariance."
            ),
        })
        if (within_pdf_covariance_complete and all(
                name in candidate_pdf_covariances for name in active_pdf_names
        )):
            total_model_averaged_covariance = np.zeros_like(between_model_covariance)
            for name in active_pdf_names:
                delta_pdf = candidate_pdfs[name] - model_averaged_pdf
                total_model_averaged_covariance += normalized_pdf_weights[name] * (
                    candidate_pdf_covariances[name] + np.outer(delta_pdf, delta_pdf)
                )
            total_model_averaged_covariance = 0.5 * (
                total_model_averaged_covariance + total_model_averaged_covariance.T
            )
            model_selection_uncertainty[
                "model_averaged_projected_evdf_covariance_s2_per_m2"
            ] = total_model_averaged_covariance
            model_selection_uncertainty[
                "model_averaged_projected_evdf_standard_uncertainty_s_per_m"
            ] = np.sqrt(np.maximum(np.diag(total_model_averaged_covariance), 0.0))

            # Propagate candidate-family uncertainty through the same exact
            # piecewise-linear physical-moment functionals as the selected EVDF.
            model_moments_exact = _piecewise_linear_evdf_moments(
                velocity, model_averaged_pdf
            )
            model_moment_jacobian = model_moments_exact["moment_jacobian"]
            moment_order = [
                "mean_velocity_parallel_m_s",
                "velocity_parallel_variance_m2_s2",
                "velocity_parallel_standard_deviation_m_s",
                "directional_equivalent_temperature_eV",
                "central_third_velocity_moment_m3_s3",
                "central_fourth_velocity_moment_m4_s4",
                "skewness",
                "excess_kurtosis",
            ]
            model_moments = np.array([
                model_moments_exact["mean"],
                model_moments_exact["variance"],
                model_moments_exact["sigma"],
                9.1093837139e-31 * model_moments_exact["variance"] / 1.602176634e-19,
                model_moments_exact["third"],
                model_moments_exact["fourth"],
                model_moments_exact["skewness"],
                model_moments_exact["excess_kurtosis"],
            ])
            between_moment_covariance = (
                model_moment_jacobian @ between_model_covariance
                @ model_moment_jacobian.T
            )
            between_moment_covariance = 0.5*(
                between_moment_covariance+between_moment_covariance.T
            )
            model_selection_uncertainty.update({
                "model_averaged_physical_moment_order": moment_order,
                "model_averaged_physical_moment_values": {
                    name: float(value)
                    for name, value in zip(moment_order, model_moments)
                },
                "between_model_physical_moment_covariance": between_moment_covariance,
                "between_model_physical_moment_standard_uncertainty": np.sqrt(
                    np.maximum(np.diag(between_moment_covariance), 0.0)
                ),
                "physical_moment_model_selection_status": (
                    "between_candidate_family_covariance_propagated_by_moment_jacobian"
                ),
            })
            if within_pdf_covariance_complete and all(
                name in candidate_pdf_covariances for name in active_pdf_names
            ):
                total_moment_covariance = (
                    model_moment_jacobian @ total_model_averaged_covariance
                    @ model_moment_jacobian.T
                )
                total_moment_covariance = 0.5*(
                    total_moment_covariance+total_moment_covariance.T
                )
                model_selection_uncertainty[
                    "model_averaged_physical_moment_covariance"
                ] = total_moment_covariance
                model_selection_uncertainty[
                    "model_averaged_physical_moment_standard_uncertainty"
                ] = np.sqrt(np.maximum(np.diag(total_moment_covariance), 0.0))
                model_selection_uncertainty[
                    "physical_moment_model_selection_status"
                ] = (
                    "within_and_between_candidate_family_covariance_propagated_by_moment_jacobian"
                )
            model_selection_uncertainty[
                "projected_evdf_uncertainty_interpretation"
            ] += (
                " The total candidate-set covariance additionally includes Akaike-weighted "
                "within-model delta-method covariance for every contributing candidate."
            )
    else:
        model_selection_uncertainty["projected_evdf_status"] = (
            "unavailable_no_valid_candidate_projected_marginals"
        )


    # A finite velocity grid can silently truncate a real high-energy tail.
    # Quantify probability in the two boundary cells at each end using the
    # same nonuniform trapezoidal measure as EVDF normalization.
    support_quadrature_weights = np.empty_like(velocity)
    support_quadrature_weights[0] = 0.5 * (velocity[1] - velocity[0])
    support_quadrature_weights[-1] = 0.5 * (velocity[-1] - velocity[-2])
    support_quadrature_weights[1:-1] = 0.5 * (velocity[2:] - velocity[:-2])
    boundary_mass_weights = np.zeros_like(velocity)
    boundary_mass_weights[:2] = support_quadrature_weights[:2]
    boundary_mass_weights[-2:] = support_quadrature_weights[-2:]
    boundary_mass_fraction = float(boundary_mass_weights @ distribution)
    boundary_mass_variance = None
    boundary_mass_standard_uncertainty = None
    if evdf_covariance_available:
        boundary_mass_variance = float(
            boundary_mass_weights @ evdf_covariance @ boundary_mass_weights
        )
        if np.isfinite(boundary_mass_variance) and boundary_mass_variance >= -1e-12:
            boundary_mass_standard_uncertainty = float(
                np.sqrt(max(boundary_mass_variance, 0.0))
            )
        else:
            boundary_mass_variance = None
    velocity_support_diagnostic = {
        "boundary_mass_fraction": boundary_mass_fraction,
        "boundary_mass_standard_uncertainty": boundary_mass_standard_uncertainty,
        "boundary_mass_fraction_limit": float(boundary_mass_fraction_limit),
        "status": (
            "support_truncation_suspected"
            if boundary_mass_fraction > float(boundary_mass_fraction_limit)
            else "boundary_mass_below_declared_limit"
        ),
        "boundary_cells_per_side": 2,
        "integration": "same_nonuniform_trapezoidal_probability_measure_as_evdf_normalization",
        "interpretation": (
            "Probability accumulated in the two outer velocity cells at either grid boundary. "
            "A value above the declared limit indicates that the finite velocity support may "
            "truncate an unresolved EVDF tail; enlarge or independently justify the velocity "
            "domain before interpreting tail moments. This is a support diagnostic, not a "
            "correction or a confidence interval."
        ),
    }

    higher_order_moment_validity = {
        "status": (
            "support_truncation_suspected"
            if boundary_mass_fraction > float(boundary_mass_fraction_limit)
            else "within_declared_support_screen"
        ),
        "quantitative_reporting_allowed": bool(
            boundary_mass_fraction <= float(boundary_mass_fraction_limit)
        ),
        "boundary_mass_fraction": boundary_mass_fraction,
        "boundary_mass_fraction_limit": float(boundary_mass_fraction_limit),
        "affected_quantities": [
            "central_third_velocity_moment_m3_s3",
            "central_fourth_velocity_moment_m4_s4",
            "central_fifth_velocity_moment_m5_s5",
            "central_sixth_velocity_moment_m6_s6",
            "standardized_fifth_velocity_moment",
            "standardized_sixth_velocity_moment",
            "standardized_sixth_cumulant",
            "skewness",
            "excess_kurtosis",
            "projected_parallel_kinetic_energy_flux",
        ],
        "reason": (
            "Higher-order moments weight the velocity tails by |v-u|^3 or |v-u|^4. "
            "A finite-grid boundary probability above the declared threshold means "
            "the measured support does not constrain those tails sufficiently for "
            "quantitative reporting. Values are retained only as finite-window "
            "diagnostics; no unmeasured tail is extrapolated."
            if boundary_mass_fraction > float(boundary_mass_fraction_limit)
            else
            "The probability in the outer velocity cells is below the declared "
            "support screen. This is a necessary numerical support check, not proof "
            "that the unmeasured EVDF tail is physically negligible."
        ),
        "finite_window_values_are_still_returned": True,
        "tail_extrapolation_performed": False,
        "full_three_dimensional_heat_flux_identified": False,
    }

    return {
        "laser_spectral_profile": laser_source_metadata or {"assumption": "monochromatic_incident_laser"},
        "velocity_support_diagnostic": velocity_support_diagnostic,
        "higher_order_moment_validity": higher_order_moment_validity,
        "velocity_parallel_m_s": velocity,
        "evdf_parallel_s_per_m": distribution,
        "evdf_normalization": integral(distribution),
        "mean_velocity_parallel_m_s": mean_v,
        "velocity_parallel_standard_deviation_m_s": sigma_v,
        "directional_equivalent_temperature_eV": directional_temperature_ev,
        "directional_equivalent_temperature_equation": "T_eq,q[eV] = (m_e/e) * Var(v_q)",
        "directional_temperature_interpretation": (
            "Second-moment-equivalent temperature of the measured q-parallel marginal. "
            "It equals thermodynamic electron temperature only for an isotropic or "
            "directionally Maxwellian closure with the corresponding assumptions; "
            "for a general non-Maxwellian EVDF it is not a complete thermodynamic state."
        ),
        "velocity_moment_covariance_order": moment_covariance_order,
        "velocity_moment_quadrature": "exact_intervalwise_three_point_Gauss_Legendre_for_piecewise_linear_EVDF_through_fourth_order",
        "velocity_moment_jacobian": (
            moment_jacobian if evdf_covariance_available else None
        ),
        "velocity_moment_covariance": moment_covariance,
        "velocity_moment_covariance_including_scattering_geometry": moment_covariance_including_geometry,
        "scattering_geometry_velocity_moment_covariance": geometry_moment_covariance,
        "velocity_moment_standard_uncertainty": moment_standard_uncertainty,
        "velocity_moment_covariance_including_geometry": moment_covariance_including_geometry,
        "velocity_moment_standard_uncertainty_including_geometry": ({name: float(np.sqrt(max(float(moment_covariance_including_geometry[i, i]), 0.0))) for i, name in enumerate(moment_covariance_order)} if moment_covariance_including_geometry is not None else None),
        "extended_velocity_moment_order": extended_moment_order,
        "extended_velocity_moment_quadrature": (
            "exact_intervalwise_four_point_Gauss_Legendre_for_piecewise_linear_EVDF_through_sixth_order"
        ),
        "extended_velocity_moments": {
            "central_fifth_velocity_moment_m5_s5": float(selected_moments_through_sixth["fifth"]),
            "central_sixth_velocity_moment_m6_s6": float(selected_moments_through_sixth["sixth"]),
            "standardized_fifth_velocity_moment": float(selected_moments_through_sixth["standardized_fifth"]),
            "standardized_sixth_velocity_moment": float(selected_moments_through_sixth["standardized_sixth"]),
            "standardized_sixth_cumulant": float(selected_moments_through_sixth["standardized_sixth_cumulant"]),
        },
        "extended_velocity_moment_jacobian": extended_moment_jacobian if evdf_covariance_available else None,
        "extended_velocity_moment_covariance": extended_moment_covariance,
        "extended_velocity_moment_standard_uncertainty": extended_moment_standard_uncertainty,
        "extended_velocity_moment_covariance_including_scattering_geometry": extended_moment_covariance_including_geometry,
        "extended_scattering_geometry_velocity_moment_covariance": extended_geometry_moment_covariance,
        "extended_velocity_moment_regularization_choice_covariance": extended_regularization_moment_covariance,
        "extended_velocity_moment_regularization_choice_standard_spread": extended_regularization_moment_standard_spread,
        "extended_velocity_moment_covariance_interpretation": (
            "Delta-method covariance of exact interval-wise piecewise-linear central moments through sixth order and standardized fifth/sixth moments; conditional on the selected EVDF active set, grid, response, background and regularization. Geometry covariance is reported separately and added only under the supplied independent calibration covariance."
        ),

        "velocity_moment_uncertainty_status": (
            "delta_method_propagated_from_normalized_evdf_covariance"
            if moment_covariance is not None else
            "unavailable_evdf_covariance_not_finite_or_not_identifiable"
        ),
        "velocity_moment_covariance_interpretation": (
            "First-order Jacobian propagation of the conditional normalized-EVDF covariance through exact interval-wise piecewise-linear moments; correlations among flow, directional variance, equivalent temperature, central third/fourth moments, skewness and kurtosis are retained."
            if moment_covariance is not None else
            "No physical-moment uncertainty is reported because a finite normalized-EVDF covariance is unavailable."
        ),
        "central_third_velocity_moment_m3_s3": float(central_third_moment),
        "central_fourth_velocity_moment_m4_s4": float(central_fourth_moment),
        "extended_central_velocity_moment_equations": {
            "fifth": "mu_5 = integral((v_parallel-u_parallel)^5 f_q(v_parallel) dv_parallel)",
            "sixth": "mu_6 = integral((v_parallel-u_parallel)^6 f_q(v_parallel) dv_parallel)",
            "standardized_fifth": "gamma_5 = mu_5 / sigma_parallel^5",
            "standardized_sixth": "gamma_6 = mu_6 / sigma_parallel^6",
            "standardized_sixth_cumulant": "kappa_6/sigma_parallel^6 = gamma_6 - 15*mu_4/sigma_parallel^4 - 10*gamma_1^2 + 30",
        },
        "central_velocity_moment_equations": {
            "third": "mu_3 = integral((v_parallel-u_parallel)^3 f_q(v_parallel) dv_parallel)",
            "fourth": "mu_4 = integral((v_parallel-u_parallel)^4 f_q(v_parallel) dv_parallel)",
            "skewness": "gamma_1 = mu_3 / sigma_parallel^3",
            "excess_kurtosis": "gamma_2 = mu_4 / sigma_parallel^4 - 3",
        },
        "heat_flux_identifiability": {
            "status": "not_identified_from_single_projected_marginal",
            "reason": "The full parallel heat flux requires the conditional perpendicular kinetic-energy contribution in the 3-D EVDF; the projected third central moment alone is not the complete heat-flux moment.",
            "available_projected_moment": "central_third_velocity_moment_m3_s3",
        },
        "skewness": float(skewness),
        "excess_kurtosis": float(excess_kurtosis),
        "fitted_spectrum": fitted,
        "residual": residual,
        "residual_sum_squares": float(np.sum(residual**2)),
        "fit_quality": fit_quality,
        "regularization_strength": selected_regularization_strength,
        "regularization_selection": (
            "generalized_cross_validation_over_logarithmic_candidate_grid"
            if regularization_strength is None else "explicit_researcher_supplied_value"
        ),
        "regularization_candidates": regularization_candidates.copy(),
        "regularization_gcv_scores": np.asarray(gcv_scores, dtype=float),
        "regularization_sensitivity": regularization_sensitivity,
        "regularization_selection_uncertainty": regularization_selection_uncertainty,
        "regularization": "non-negative second-difference Tikhonov",
        "evdf_covariance": evdf_covariance,
        "evdf_covariance_including_scattering_geometry": evdf_covariance_including_geometry,
        "scattering_angle_uncertainty_rad": scattering_angle_uncertainty_rad,
        "evdf_scattering_angle_sensitivity_s_per_m_per_rad": evdf_scattering_angle_sensitivity,
        "scattering_geometry_evdf_covariance_s2_per_m2": geometry_evdf_covariance,
        "scattering_geometry_covariance_status": "first_order_fixed_active_set_implicit_sensitivity" if geometry_evdf_covariance is not None else "not_requested",
        "evdf_standard_uncertainty_s_per_m": evdf_standard_uncertainty,        "evdf_standard_uncertainty_including_geometry_s_per_m": (np.sqrt(np.maximum(np.diag(evdf_covariance_including_geometry), 0.0)) if evdf_covariance_including_geometry is not None else None),
        "laser_wavelength_uncertainty_nm": laser_wavelength_uncertainty_nm,
        "laser_angle_covariance_nm_rad": float(laser_angle_covariance_nm_rad),
        "laser_wavelength_evdf_sensitivity_s_per_m_per_nm": evdf_laser_wavelength_sensitivity,
        "joint_laser_angle_calibration_covariance_nm2_rad": geometry_input_covariance,
        "joint_geometry_sensitivity_matrix": geometry_sensitivity_matrix,
        "geometry_uncertainty_covariance_included": geometry_evdf_covariance is not None,

        "evdf_covariance_available": evdf_covariance_available,
        "evdf_covariance_method": "frequentist_fixed_active_set_tikhonov_sandwich",
        "evdf_uncertainty_interpretation": (
            "Frequentist local sampling covariance H^-1 A.T A H^-1 for the fixed active set "
            "and selected regularization, propagated through EVDF normalization; conditional "
            "on the selected grid, response, background and regularization. It excludes "
            "regularization-selection uncertainty and is not a posterior or experimental validation."
        ),
        "measurement_uncertainty_model": uncertainty_model,
        "model_discrepancy_covariance": (
            None if discrepancy_covariance_matrix is None else discrepancy_covariance_matrix.copy()
        ),
        "model_discrepancy_covariance_included": discrepancy_covariance_matrix is not None,
        "systematic_covariance": (
            None if systematic_covariance_matrix is None else systematic_covariance_matrix.copy()
        ),
        "systematic_covariance_included": systematic_covariance_matrix is not None,
        "additive_covariance_independence_assumption": (
            "model discrepancy and systematic components are mutually independent and independent of measurement/background errors; all omitted cross-covariances are zero by explicit assumption"
            if additive_components else "no additive model-discrepancy/systematic covariance supplied"
        ),
        "background_uncertainty_included": background_covariance_matrix is not None,
        "signal_background_cross_covariance_included": signal_background_cross_covariance is not None,
        "residual_covariance_interpretation": (
            "Cov(signal-background)=Cov(signal)+Cov(background)-Cov(signal,background)-Cov(background,signal); "
            "conditional on the supplied covariance matrices"
            if residual_covariance is not None else "no signal or background uncertainty supplied; unweighted fit"
        ),
        "forward_model": "non-relativistic single-particle Doppler projection with measured source/detector response and trapezoidal velocity-space quadrature",
        "finite_window_response_loss_allowed": bool(allow_finite_window_response_loss),
        "composed_response_column_integrals": response.sum(axis=0).copy(),
        "finite_window_response_loss_preserved": bool(
            np.any(response.sum(axis=0) < 1.0 - 1e-10)
        ),
        "velocity_quadrature_weights_m_s": forward_metadata["velocity_quadrature_weights_m_s"],
        "forward_operator_column_integrated_spectral_power_per_unit_evdf": forward_metadata["column_integrated_spectral_power_per_unit_evdf"],
        "velocity_integral_discretization": "trapezoidal_finite_volume_measure_on_nodal_EVDF_density",
        "scattering_vector_projection_only": True,
        "absolute_density_identified": False,
        "numerical_design_rank": numerical_rank,
        "velocity_grid_points": int(velocity.size),
        "design_matrix_condition_number": condition,
        "parametric_model_comparison": parametric_comparison,
        "parametric_model_selection_uncertainty": model_selection_uncertainty,
        "parametric_models": ["maxwellian", "kappa_student_t", "super_gaussian"],
        "fit_success": bool(fit.success),
        "fit_status": int(fit.status),
        "fit_message": str(fit.message),
        "identifiability": {
            "primary": ["normalized one-dimensional electron-velocity marginal along the scattering vector, conditional on the selected velocity grid, response matrix, background and regularization"],
            "conditional": ["uncertainty intervals require supplied measurement uncertainty/covariance and propagation through the constrained inverse problem", "absolute density requires independent calibrated Thomson power and complete optical collection geometry"],
            "non_identifiable": ["unrestricted three-dimensional EVDF from one scattering geometry", "perpendicular velocity components and anisotropy without independent viewing geometries or explicit physical constraints", "absolute electron density from this normalized inversion"],
        },
        "limitations": [
            "This is a regularized inverse estimate; velocity-space detail finer than the singular-value-supported resolution is not identifiable.",
            "The result depends on the declared velocity grid, regularization strength, supplied background and measured response matrix; sensitivity analysis over these choices is required for scientific interpretation.",
            "Only the one-dimensional marginal along the scattering vector is reconstructed. No isotropy assumption is silently imposed.",
            "The non-relativistic Doppler mapping is not suitable for relativistic electron populations.",
            "No posterior intervals are reported by this deterministic solver; provide a measurement covariance and use a future/bootstrap or Bayesian uncertainty workflow for calibrated intervals.",
            "The directional equivalent temperature is m_e Var(v_parallel)/k_B in eV; it is not a scalar electron temperature unless isotropy is independently justified.",
            "The routine does not infer absolute density or correct/calibrate measured spectra.",
            "The projected third central velocity moment is reported, but it is not the full parallel heat flux; perpendicular-energy correlations require a 3-D EVDF or an explicit closure.",
        ],
    }


# Exact relativistic Thomson-limit projected-marginal inverse (separate from the non-relativistic routine).
from .thomson_gap_closure import reconstruct_relativistic_projected_thomson_evdf
