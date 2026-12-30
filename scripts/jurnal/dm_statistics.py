"""Fold-aware DM-HLN tests and Holm adjustment for the paper."""

import math


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot calculate mean of an empty list")
    return sum(values) / len(values)


def normal_two_sided_p_value(statistic: float) -> float:
    return math.erfc(abs(statistic) / math.sqrt(2.0))


def beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction used by the regularized beta function."""
    max_iterations = 200
    epsilon = 3.0e-14
    floor = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < floor:
        d = floor
    d = 1.0 / d
    result = d

    for iteration in range(1, max_iterations + 1):
        doubled = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + doubled) * (a + doubled))
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        result *= d * c

        coefficient = -(a + iteration) * (qab + iteration) * x / (
            (a + doubled) * (qap + doubled)
        )
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result

    raise RuntimeError("Regularized beta function did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be in [0, 1]")
    if x in (0.0, 1.0):
        return x
    log_term = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_term)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_two_sided_p_value(statistic: float, degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        raise ValueError("degrees_of_freedom must be positive")
    x = degrees_of_freedom / (degrees_of_freedom + statistic * statistic)
    return regularized_incomplete_beta(degrees_of_freedom / 2.0, 0.5, x)


def newey_west_long_run_variance(
    differentials: list[float], fold_ids: list[int], max_lag: int
) -> float:
    sample_size = len(differentials)
    average = mean(differentials)
    centered = [value - average for value in differentials]
    variance = sum(value * value for value in centered) / sample_size

    for lag in range(1, max_lag + 1):
        covariance_sum = 0.0
        for index in range(lag, sample_size):
            if fold_ids[index] == fold_ids[index - lag]:
                covariance_sum += centered[index] * centered[index - lag]
        autocovariance = covariance_sum / sample_size
        weight = 1.0 - lag / (max_lag + 1.0)
        variance += 2.0 * weight * autocovariance
    return variance


def dm_result(differentials: list[float], fold_ids: list[int], lag: int) -> dict[str, float]:
    sample_size = len(differentials)
    mean_difference = mean(differentials)
    long_run_variance = newey_west_long_run_variance(differentials, fold_ids, lag)
    standard_error = math.sqrt(long_run_variance / sample_size) if long_run_variance > 0.0 else 0.0
    if standard_error == 0.0:
        statistic = math.copysign(math.inf, mean_difference) if mean_difference else 0.0
    else:
        statistic = mean_difference / standard_error

    # Harvey-Leybourne-Newbold correction for a one-step forecast horizon (h=1).
    hln_factor = math.sqrt((sample_size - 1.0) / sample_size)
    hln_statistic = statistic * hln_factor
    return {
        "mean_difference": mean_difference,
        "dm_statistic": statistic,
        "dm_p_normal": normal_two_sided_p_value(statistic),
        "hln_statistic": hln_statistic,
        "hln_p_student_t": student_t_two_sided_p_value(hln_statistic, sample_size - 1),
    }


def holm_adjust(rows: list[dict[str, object]], p_key: str, output_key: str) -> None:
    ordered = sorted(rows, key=lambda row: float(row[p_key]))
    previous = 0.0
    total = len(ordered)
    for rank, row in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * float(row[p_key]))
        adjusted = max(previous, adjusted)
        row[output_key] = adjusted
        previous = adjusted
