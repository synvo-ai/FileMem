"""Stored observations that belong to a stretch of a recording."""

import re

_TIME_RANGE = re.compile(r"^(?:segment|time):([0-9.]+)-([0-9.]+)s$")


def timed_observation(unit):
    """Turn a stored unit back into the observation it came from."""
    observation = {"locator": unit["locator"], "observation": unit["text"]}
    match = _TIME_RANGE.match(unit["locator"] or "")
    if match:
        observation["start"], observation["end"] = float(match.group(1)), float(match.group(2))
    return observation
