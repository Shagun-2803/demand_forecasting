"""Turn forecast errors into a simple safety stock."""

import math
from statistics import NormalDist


def z_value(service_level):
    """Return z: how many standard deviations cover this share of cases.

    Example: a service level of 0.95 gives about 1.64.
    """
    if not 0.5 <= service_level < 1:
        raise ValueError("The service level must be at least 0.5 and below 1.")
    return NormalDist().inv_cdf(service_level)


def safety_stock(error_std, service_level, lead_time_weeks):
    """Return z x standard deviation of forecast error x sqrt(lead time).

    error_std is the standard deviation of the WEEKLY forecast error, so the
    lead time must be in weeks too. The result is rounded up to whole units.
    """
    if error_std < 0 or lead_time_weeks <= 0:
        raise ValueError("error_std cannot be negative and lead time must be positive.")
    return math.ceil(z_value(service_level) * error_std * math.sqrt(lead_time_weeks))
