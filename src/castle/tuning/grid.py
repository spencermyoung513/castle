from decimal import Decimal
from math import isfinite


def boundaries(space: dict[str, list[int | float]], hparams: dict) -> list[str]:
    bounds = []
    for name, values in space.items():
        if len(values) < 2:
            continue
        value = hparams[name]
        if value == min(values):
            bounds.append(f"{name}={value} (lower bound)")
        elif value == max(values):
            bounds.append(f"{name}={value} (upper bound)")
    return bounds


def extensions(
    space: dict[str, list[int | float]],
    winner: dict[str, int | float],
    factors: dict[str, float],
) -> dict[str, float]:
    additions = {}
    for name, factor in factors.items():
        values = space.get(name, [])
        if len(values) < 2:
            continue
        value = winner[name]
        if value == min(values):
            proposal = float(Decimal(str(value)) / Decimal(str(factor)))
        elif value == max(values):
            proposal = float(Decimal(str(value)) * Decimal(str(factor)))
        else:
            continue
        if isfinite(proposal) and proposal > 0 and proposal not in values:
            additions[name] = proposal
    return additions
