"""Numbers in a config: exponents that YAML leaves as text, and whole-number counts."""

import math
import re

# PyYAML reads a float as a string when its mantissa has no dot or its exponent no sign: 1e-6, 2e1, 1.0e6
_YAML_EXPONENT = re.compile(r'[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+')
# text also when it looks like a number, and a manifest that belongs to the user
_TEXT_KEYS = ('name', 'dir_to_monitor', 'capability_manifest')
_TEXT_ENDINGS = ('_name', '_dir', '_path', '_file', '_id')


def read_exponents(node):
    """`node` (a config mapping, list or value) with the exponent numbers PyYAML left as strings converted
    in place: a whole one to an int (`1e5` is 100000), any other to a float. Names, paths and ids stay text.
    Quotes do not keep other text: they are gone once the YAML is read."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in _TEXT_KEYS and not str(key).endswith(_TEXT_ENDINGS):
                node[key] = read_exponents(value)
    elif type(node) in (list, tuple):
        return type(node)(read_exponents(value) for value in node)
    elif isinstance(node, str) and _YAML_EXPONENT.fullmatch(node.strip()):
        value = float(node)
        if math.isfinite(value):   # 12e4567 is a commit hash, not a number
            return int(value) if value.is_integer() and abs(value) < 2 ** 53 else value
    return node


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
