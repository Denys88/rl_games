"""Whole-number config values: frame, step and size counts."""

import math


def config_count(config, key, default=None, minimum=None):
    """The whole number under `key`, or `default` when the key is missing or null.

    PyYAML reads `1e5`, `1.0e5` and `1e+5` as strings and `1.0e+5` as a float, so a count written
    with an exponent arrives as either. Both are accepted when the value is a whole number.
    Anything else raises a ValueError that names the key: a count used as it came fails later
    with a TypeError that does not.
    """
    value = config.get(key)
    if value is None:
        return default
    number = None
    if not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            pass
    if number is None or not math.isfinite(number) or number != int(number):
        raise ValueError(f"{key} must be a whole number, got {value!r}")
    count = int(number)
    if minimum is not None and count < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value!r}")
    return count
