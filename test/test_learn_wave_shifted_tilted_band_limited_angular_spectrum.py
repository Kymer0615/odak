"""Tests for shifted and tilted band-limited angular-spectrum propagation."""

import math

import torch

import odak


WAVELENGTH = 532e-9
PIXEL_PITCH = 4e-6
DISTANCE = 1e-3


def _rotation_matrix(tilt_x, tilt_y):
    """Build ``R_y R_x`` without detaching differentiable angle tensors.

    Parameters
    ----------
    tilt_x : torch.Tensor
        Rotation about the source X axis in radians.
    tilt_y : torch.Tensor
        Rotation about the source Y axis in radians.

    Returns
    -------
    rotation_matrix : torch.Tensor
        Three-dimensional rotation matrix.

    Raises
    ------
    ...
    """
    one = torch.ones_like(tilt_x)
    zero = torch.zeros_like(tilt_x)
    cosine_x, sine_x = torch.cos(tilt_x), torch.sin(tilt_x)
    cosine_y, sine_y = torch.cos(tilt_y), torch.sin(tilt_y)
    rotation_x = torch.stack(
        (one, zero, zero, zero, cosine_x, -sine_x, zero, sine_x, cosine_x)
    ).reshape(3, 3)
    rotation_y = torch.stack(
        (cosine_y, zero, sine_y, zero, one, zero, -sine_y, zero, cosine_y)
    ).reshape(3, 3)
    return rotation_y @ rotation_x


def _smooth_spectral_field(rows, columns):
    """Create a complex field with a smooth, compact residual spectrum.

    Parameters
    ----------
    rows : int
        Number of field rows.
    columns : int
        Number of field columns.

    Returns
    -------
    field : torch.Tensor
        Complex spatial-domain field.

    Raises
    ------
    ...
    """
    fy = torch.linspace(-1.0, 1.0, rows)[:, None]
    fx = torch.linspace(-1.0, 1.0, columns)[None, :]
    amplitude = torch.exp(-((fx / 0.25) ** 2 + (fy / 0.22) ** 2))
    spectrum = amplitude * torch.exp(1j * (0.3 * fx - 0.2 * fy))
    return torch.fft.ifft2(torch.fft.ifftshift(spectrum.to(torch.complex64)))


def _errors(actual, expected):
    """Return normalized intensity and global-phase-aligned field metrics.

    Parameters
    ----------
    actual : torch.Tensor
        Actual complex field.
    expected : torch.Tensor
        Reference complex field.

    Returns
    -------
    intensity_error : torch.Tensor
        Error between unit-norm intensity arrays.
    field_error : torch.Tensor
        Relative complex error after global phase alignment.
    correlation : torch.Tensor
        Magnitude of normalized complex correlation.

    Raises
    ------
    ...
    """
    actual_intensity = torch.abs(actual) ** 2
    expected_intensity = torch.abs(expected) ** 2
    intensity_error = torch.linalg.vector_norm(
        actual_intensity / torch.linalg.vector_norm(actual_intensity)
        - expected_intensity / torch.linalg.vector_norm(expected_intensity)
    )
    inner_product = torch.sum(torch.conj(expected) * actual)
    phase = torch.exp(-1j * torch.angle(inner_product))
    field_error = torch.linalg.vector_norm(actual * phase - expected) / torch.linalg.vector_norm(expected)
    correlation = torch.abs(inner_product) / (
        torch.linalg.vector_norm(actual) * torch.linalg.vector_norm(expected)
    )
    return intensity_error, field_error, correlation


def _frequency_grid(rows, columns, pixel_pitch=PIXEL_PITCH):
    """Reproduce the residual-frequency grid used by Odak BASM kernels.

    Parameters
    ----------
    rows : int
        Number of rows/Y samples.
    columns : int
        Number of columns/X samples.
    pixel_pitch : float
        Pixel pitch in metres.

    Returns
    -------
    FY : torch.Tensor
        Y frequency at each spectral sample.
    FX : torch.Tensor
        X frequency at each spectral sample.

    Raises
    ------
    ...
    """
    y_extent = pixel_pitch * rows
    x_extent = pixel_pitch * columns
    fy = torch.linspace(
        -1 / (2 * pixel_pitch) + 0.5 / (2 * y_extent),
        1 / (2 * pixel_pitch) - 0.5 / (2 * y_extent),
        rows,
    )
    fx = torch.linspace(
        -1 / (2 * pixel_pitch) + 0.5 / (2 * x_extent),
        1 / (2 * pixel_pitch) - 0.5 / (2 * x_extent),
        columns,
    )
    return torch.meshgrid(fy, fx, indexing="ij")


def _direct_angular_spectrum(field, rotation_matrix, offset_fx, offset_fy, distance=DISTANCE):
    """Directly synthesize source plane waves at points on the tilted plane.

    Parameters
    ----------
    field : torch.Tensor
        Source residual/baseband field.
    rotation_matrix : torch.Tensor
        Target-to-source coordinate rotation.
    offset_fx : float
        Source X carrier in cycles per metre.
    offset_fy : float
        Source Y carrier in cycles per metre.
    distance : float
        Source-to-target-centre distance in metres.

    Returns
    -------
    result : torch.Tensor
        Directly synthesized target residual/baseband field.

    Raises
    ------
    ...
    """
    rows, columns = field.shape
    FY, FX = _frequency_grid(rows, columns)
    fz = torch.sqrt(
        torch.clamp(1 / WAVELENGTH**2 - (FX + offset_fx) ** 2 - (FY + offset_fy) ** 2, min=0.0)
    )
    source_frequency = torch.stack((FX + offset_fx, FY + offset_fy, fz), dim=-1)
    target_frequency = torch.einsum("ij,hwj->hwi", rotation_matrix.T, source_frequency)
    carrier_fz = math.sqrt(1 / WAVELENGTH**2 - offset_fx**2 - offset_fy**2)
    carrier_source = torch.tensor([offset_fx, offset_fy, carrier_fz])
    carrier_target = rotation_matrix.T @ carrier_source
    target_residual = target_frequency[..., :2] - carrier_target[:2]

    kernel = odak.learn.wave.get_shifted_band_limited_angular_spectrum_kernel(
        rows, columns, PIXEL_PITCH, WAVELENGTH, distance, offset_fx, offset_fy
    )
    source_spectrum = torch.fft.fftshift(torch.fft.fft2(field)) * kernel
    frequency_step_y = FY[1, 0] - FY[0, 0]
    frequency_step_x = FX[0, 1] - FX[0, 0]
    y = (torch.arange(rows) - rows // 2) / (rows * frequency_step_y)
    x = (torch.arange(columns) - columns // 2) / (columns * frequency_step_x)
    Y, X = torch.meshgrid(y, x, indexing="ij")

    result = torch.zeros_like(field)
    for row in range(rows):
        for column in range(columns):
            phase = 2j * torch.pi * (
                target_residual[row, column, 0] * X + target_residual[row, column, 1] * Y
            )
            result = result + source_spectrum[row, column] * torch.exp(phase) / (rows * columns)
    return torch.fft.ifftshift(result)


def _spectral_centroid(field):
    """Calculate the residual-frequency centroid of a field.

    Parameters
    ----------
    field : torch.Tensor
        Complex field.

    Returns
    -------
    centroid : torch.Tensor
        X then Y spectral centroid in cycles per metre.

    Raises
    ------
    ...
    """
    FY, FX = _frequency_grid(*field.shape)
    intensity = torch.abs(torch.fft.fftshift(torch.fft.fft2(field))) ** 2
    normalization = torch.sum(intensity)
    return torch.stack((torch.sum(FX * intensity), torch.sum(FY * intensity))) / normalization


def _energy_ratio(actual, expected):
    """Return actual total intensity divided by reference total intensity.

    Parameters
    ----------
    actual : torch.Tensor
        Actual complex field.
    expected : torch.Tensor
        Reference complex field.

    Returns
    -------
    ratio : torch.Tensor
        Ratio of summed squared amplitudes.

    Raises
    ------
    ...
    """
    return torch.sum(torch.abs(actual) ** 2) / torch.sum(torch.abs(expected) ** 2)


def test_identity_rotation_matches_shifted_basm_on_non_square_field():
    """Identity rotation preserves shifted BASM, including non-square axes."""
    field = _smooth_spectral_field(25, 31)
    expected = odak.learn.wave.shifted_band_limited_angular_spectrum(
        field, None, DISTANCE, PIXEL_PITCH, WAVELENGTH, offset_fx=2e5, offset_fy=-1.5e5
    )
    actual = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
        field, None, DISTANCE, PIXEL_PITCH, WAVELENGTH, torch.eye(3), offset_fx=2e5, offset_fy=-1.5e5
    )
    intensity_error, field_error, correlation = _errors(actual, expected)
    print("identity shifted BASM errors:", float(intensity_error), float(field_error), float(correlation))
    assert intensity_error < 2e-6
    assert field_error < 2e-6
    assert correlation > 0.999999
    weighted = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
        field,
        None,
        DISTANCE,
        PIXEL_PITCH,
        WAVELENGTH,
        torch.eye(3),
        offset_fx=2e5,
        offset_fy=-1.5e5,
        weight=True,
    )
    assert torch.allclose(actual, weighted)


def test_zero_shift_identity_rotation_matches_basm():
    """Zero carrier and identity rotation reduce to ordinary BASM."""
    field = _smooth_spectral_field(25, 31)
    expected = odak.learn.wave.band_limited_angular_spectrum(
        field, None, DISTANCE, PIXEL_PITCH, WAVELENGTH
    )
    actual = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
        field, None, DISTANCE, PIXEL_PITCH, WAVELENGTH, torch.eye(3)
    )
    intensity_error, field_error, correlation = _errors(actual, expected)
    print("identity BASM errors:", float(intensity_error), float(field_error), float(correlation))
    assert intensity_error < 2e-6
    assert field_error < 2e-6
    assert correlation > 0.999999


def test_tilt_sign_and_axis_convention():
    """Opposite X/Y tilts move the matching spectral axes with documented signs."""
    rows, columns = 65, 79
    FY, FX = _frequency_grid(rows, columns)
    source_centre = torch.tensor([6e4, -8e4])
    source_spectrum = torch.exp(
        -((FX - source_centre[0]) ** 2 + (FY - source_centre[1]) ** 2) / (2 * (1.2e4) ** 2)
    ).to(torch.complex64)
    field = torch.fft.ifft2(torch.fft.ifftshift(source_spectrum))
    angle = torch.tensor(math.radians(10.0))
    zero = torch.tensor(0.0)
    rotations = {
        "x_positive": _rotation_matrix(angle, zero),
        "x_negative": _rotation_matrix(-angle, zero),
        "y_positive": _rotation_matrix(zero, angle),
        "y_negative": _rotation_matrix(zero, -angle),
    }
    centroids = {}
    for name, rotation in rotations.items():
        propagated = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
            field, None, 2e-4, PIXEL_PITCH, WAVELENGTH, rotation, offset_fx=3e5, offset_fy=-2e5
        )
        centroids[name] = _spectral_centroid(propagated)

    x_tilt_difference = centroids["x_positive"] - centroids["x_negative"]
    y_tilt_difference = centroids["y_positive"] - centroids["y_negative"]
    assert torch.abs(x_tilt_difference[1]) > 4 * torch.abs(x_tilt_difference[0])
    assert torch.abs(y_tilt_difference[0]) > 4 * torch.abs(y_tilt_difference[1])
    assert x_tilt_difference[1] < 0.0
    assert y_tilt_difference[0] > 0.0


def test_single_plane_wave_frequency_and_jacobian():
    """A single plane wave follows R.T, carrier recentering, and the Jacobian."""
    rows, columns = 129, 129
    residual_fx = 35.0 / (columns * PIXEL_PITCH)
    residual_fy = -28.0 / (rows * PIXEL_PITCH)
    y = torch.arange(rows) * PIXEL_PITCH
    x = torch.arange(columns) * PIXEL_PITCH
    Y, X = torch.meshgrid(y, x, indexing="ij")
    field = torch.exp(2j * torch.pi * (residual_fx * X + residual_fy * Y)).to(torch.complex64)
    frequency_step = 1.0 / (columns * PIXEL_PITCH)

    for offset_fx, offset_fy in ((0.0, 0.0), (3e5, -2e5)):
        source_fz = math.sqrt(
            1 / WAVELENGTH**2 - (residual_fx + offset_fx) ** 2 - (residual_fy + offset_fy) ** 2
        )
        carrier_fz = math.sqrt(1 / WAVELENGTH**2 - offset_fx**2 - offset_fy**2)
        source_frequency = torch.tensor([residual_fx + offset_fx, residual_fy + offset_fy, source_fz])
        carrier_source = torch.tensor([offset_fx, offset_fy, carrier_fz])

        for angle_degrees in (5.0, 10.0, 20.0, 30.0):
            angle = torch.tensor(math.radians(angle_degrees))
            rotation = _rotation_matrix(angle, -0.35 * angle)
            target_frequency = rotation.T @ source_frequency
            target_carrier = rotation.T @ carrier_source
            expected_residual = target_frequency[:2] - target_carrier[:2]

            propagated = {}
            for weight in (False, True):
                propagated[weight] = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
                    field,
                    None,
                    0.0,
                    PIXEL_PITCH,
                    WAVELENGTH,
                    rotation,
                    offset_fx=offset_fx,
                    offset_fy=offset_fy,
                    weight=weight,
                )
            observed_residual = _spectral_centroid(propagated[False])
            frequency_error = torch.abs(observed_residual - expected_residual)
            assert torch.all(frequency_error < frequency_step)

            uniformity_unweighted = torch.std(torch.abs(propagated[False])) / torch.mean(
                torch.abs(propagated[False])
            )
            uniformity_weighted = torch.std(torch.abs(propagated[True])) / torch.mean(
                torch.abs(propagated[True])
            )
            assert torch.abs(uniformity_weighted - uniformity_unweighted) < 2e-3

            expected_jacobian = torch.abs(source_frequency[2] / target_frequency[2])
            measured_amplitude_ratio = torch.sqrt(_energy_ratio(propagated[True], propagated[False]))
            assert torch.abs(measured_amplitude_ratio - expected_jacobian) < 2e-3

            print(
                "plane wave:",
                (offset_fx, offset_fy),
                angle_degrees,
                expected_residual.tolist(),
                observed_residual.tolist(),
                float(uniformity_unweighted),
                float(uniformity_weighted),
            )


def test_simultaneous_shift_and_tilt_against_direct_reference():
    """Sweep combined carrier and tilt against direct plane-wave synthesis."""
    field = _smooth_spectral_field(25, 31)
    for angle_degrees in (0.0, 5.0, 10.0, 20.0, 30.0, 40.0):
        angle = torch.tensor(math.radians(angle_degrees))
        rotation = _rotation_matrix(angle, -0.4 * angle)
        expected = _direct_angular_spectrum(field, rotation, 2e5, -1.5e5)
        metrics = {}
        for weight in (False, True):
            actual = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
                field,
                None,
                DISTANCE,
                PIXEL_PITCH,
                WAVELENGTH,
                rotation,
                offset_fx=2e5,
                offset_fy=-1.5e5,
                weight=weight,
            )
            metrics[weight] = (*_errors(actual, expected), _energy_ratio(actual, expected))
            print(
                "direct reference:",
                angle_degrees,
                weight,
                *(float(value) for value in metrics[weight]),
            )

        if angle_degrees in (5.0, 10.0, 20.0):
            maximum_intensity_error = {5.0: 0.025, 10.0: 0.04, 20.0: 0.11}[angle_degrees]
            maximum_field_error = {5.0: 0.03, 10.0: 0.06, 20.0: 0.16}[angle_degrees]
            assert metrics[False][0] < maximum_intensity_error
            assert metrics[False][1] < maximum_field_error
        assert metrics[False][2] > 0.98
        assert metrics[True][2] > 0.98
        if angle_degrees > 0.0:
            assert metrics[True][0] <= metrics[False][0]
            assert metrics[True][1] <= metrics[False][1]
            assert torch.abs(metrics[True][3] - 1.0) < torch.abs(metrics[False][3] - 1.0)


def test_increased_spectral_sampling_reduces_interpolation_error():
    """Spatial zero-padding reduces pure rotation/resampling error."""
    field = _smooth_spectral_field(25, 31)
    centred_field = torch.fft.fftshift(field)
    padded_centred_field = torch.zeros(49, 61, dtype=field.dtype)
    padded_centred_field[12:37, 15:46] = centred_field
    fields = {
        "base": field,
        "padded": torch.fft.ifftshift(padded_centred_field),
    }

    errors = {}
    for angle_degrees in (0.0, 5.0, 10.0, 20.0, 30.0, 40.0):
        angle = torch.tensor(math.radians(angle_degrees))
        rotation = _rotation_matrix(angle, -0.4 * angle)
        for sampling, sampled_field in fields.items():
            expected = _direct_angular_spectrum(
                sampled_field, rotation, 2e5, -1.5e5, distance=0.0
            )
            for weight in (False, True):
                actual = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
                    sampled_field,
                    None,
                    0.0,
                    PIXEL_PITCH,
                    WAVELENGTH,
                    rotation,
                    offset_fx=2e5,
                    offset_fy=-1.5e5,
                    weight=weight,
                )
                errors[(angle_degrees, sampling, weight)] = _errors(actual, expected)
                print(
                    "sampling diagnostic:",
                    angle_degrees,
                    sampling,
                    weight,
                    *(float(value) for value in errors[(angle_degrees, sampling, weight)]),
                )

        if angle_degrees > 0.0:
            for weight in (False, True):
                base_metrics = errors[(angle_degrees, "base", weight)]
                padded_metrics = errors[(angle_degrees, "padded", weight)]
                assert padded_metrics[0] < base_metrics[0]
                assert padded_metrics[1] < base_metrics[1]
                assert padded_metrics[2] >= base_metrics[2]


def test_gradients_reach_tilts_and_input_field():
    """Interpolation produces finite, non-zero gradients for field and tilt angles."""
    for weight in (False, True):
        field = _smooth_spectral_field(21, 27).detach().requires_grad_(True)
        tilt_x = torch.tensor(math.radians(7.0), requires_grad=True)
        tilt_y = torch.tensor(math.radians(-4.0), requires_grad=True)
        rotation = _rotation_matrix(tilt_x, tilt_y)
        propagated = odak.learn.wave.shifted_tilted_band_limited_angular_spectrum(
            field,
            None,
            5e-4,
            PIXEL_PITCH,
            WAVELENGTH,
            rotation,
            offset_fx=1.8e5,
            offset_fy=-1.2e5,
            weight=weight,
        )
        row_weight = torch.linspace(0.5, 1.5, propagated.shape[0])[:, None]
        column_weight = torch.linspace(0.7, 1.3, propagated.shape[1])[None, :]
        loss = torch.sum(torch.abs(propagated) ** 2 * row_weight * column_weight)
        loss.backward()

        print(
            "gradient magnitudes:",
            weight,
            float(torch.abs(tilt_x.grad)),
            float(torch.abs(tilt_y.grad)),
            float(torch.linalg.vector_norm(field.grad)),
        )
        assert field.grad is not None
        assert torch.isfinite(torch.view_as_real(field.grad)).all()
        assert torch.linalg.vector_norm(field.grad) > 0.0
        assert tilt_x.grad is not None and torch.isfinite(tilt_x.grad) and torch.abs(tilt_x.grad) > 0.0
        assert tilt_y.grad is not None and torch.isfinite(tilt_y.grad) and torch.abs(tilt_y.grad) > 0.0
