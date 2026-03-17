#!/usr/bin/env python3
"""Problem 4.1: Bayesian Sensor Reasoning.

This module provides reusable functions for each sub-problem in the prompt:
1) P(D=1 | C=0) for a single adjacent square
2) P(D=1 | C=1) for a single adjacent square
3) Repeat parts 1 and 2 for an improved sensor
4) Multi-square case: P(D1=1 | C=0)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorModel:
    """Binary sensor model for creaking detection."""

    true_positive: float
    false_positive: float


PRIOR_DAMAGE = 0.15
BASE_SENSOR = SensorModel(true_positive=0.85, false_positive=0.08)
NEW_SENSOR = SensorModel(true_positive=0.95, false_positive=0.02)


def posterior_damage_given_creak_observation(
    prior_damage: float,
    sensor: SensorModel,
    creaking_observed: bool,
) -> float:
    """Compute P(D=1 | C=c) for a single-square model.

    Args:
        prior_damage: Prior P(D=1).
        sensor: Sensor noise model.
        creaking_observed: True for C=1, False for C=0.

    Returns:
        Posterior probability P(D=1 | C=c).
    """

    p_d = prior_damage
    p_not_d = 1.0 - p_d

    if creaking_observed:
        p_c_given_d = sensor.true_positive
        p_c_given_not_d = sensor.false_positive
        evidence = p_c_given_d * p_d + p_c_given_not_d * p_not_d
        return (p_c_given_d * p_d) / evidence

    p_not_c_given_d = 1.0 - sensor.true_positive
    p_not_c_given_not_d = 1.0 - sensor.false_positive
    evidence = p_not_c_given_d * p_d + p_not_c_given_not_d * p_not_d
    return (p_not_c_given_d * p_d) / evidence


def probability_at_least_one_damaged(prior_each: float) -> float:
    """For two independent adjacent squares, return P(D1 or D2)."""

    return 1.0 - (1.0 - prior_each) ** 2


def posterior_d1_given_no_creak_multisquare(
    prior_each: float,
    sensor: SensorModel,
) -> float:
    """Compute P(D1=1 | C=0) for the two-adjacent-square model.

    Model details:
    - D1 and D2 are independent Bernoulli(prior_each)
    - C=1 if at least one adjacent square is damaged, passed through sensor noise:
      P(C=1 | at least one damaged) = sensor.true_positive
      P(C=1 | none damaged) = sensor.false_positive
    """

    p_d1 = prior_each
    p_not_d1 = 1.0 - p_d1

    # If D1 is damaged, "at least one damaged" is certainly true.
    p_not_c_given_d1 = 1.0 - sensor.true_positive

    # If D1 is not damaged, only D2 can create the "at least one damaged" event.
    p_at_least_one_given_not_d1 = prior_each
    p_not_c_given_not_d1 = (
        (1.0 - sensor.true_positive) * p_at_least_one_given_not_d1
        + (1.0 - sensor.false_positive) * (1.0 - p_at_least_one_given_not_d1)
    )

    p_not_c = p_not_c_given_d1 * p_d1 + p_not_c_given_not_d1 * p_not_d1
    return (p_not_c_given_d1 * p_d1) / p_not_c


def solve_problem_4_1() -> dict[str, float]:
    """Return all requested posterior values for problem 4.1."""

    base_no_creak = posterior_damage_given_creak_observation(
        prior_damage=PRIOR_DAMAGE,
        sensor=BASE_SENSOR,
        creaking_observed=False,
    )
    base_creak = posterior_damage_given_creak_observation(
        prior_damage=PRIOR_DAMAGE,
        sensor=BASE_SENSOR,
        creaking_observed=True,
    )

    new_no_creak = posterior_damage_given_creak_observation(
        prior_damage=PRIOR_DAMAGE,
        sensor=NEW_SENSOR,
        creaking_observed=False,
    )
    new_creak = posterior_damage_given_creak_observation(
        prior_damage=PRIOR_DAMAGE,
        sensor=NEW_SENSOR,
        creaking_observed=True,
    )

    multisquare_no_creak_d1 = posterior_d1_given_no_creak_multisquare(
        prior_each=PRIOR_DAMAGE,
        sensor=BASE_SENSOR,
    )

    return {
        "part1_base_no_creak": base_no_creak,
        "part2_base_creak": base_creak,
        "part3_new_no_creak": new_no_creak,
        "part3_new_creak": new_creak,
        "part4_multisquare_d1_given_no_creak": multisquare_no_creak_d1,
    }


def main() -> None:
    """Print a compact summary of numerical answers."""

    results = solve_problem_4_1()
    print("Problem 4.1 Bayesian Sensor Reasoning")
    print("-" * 42)
    for key, value in results.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
