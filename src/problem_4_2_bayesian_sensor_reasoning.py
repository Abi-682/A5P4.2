#!/usr/bin/env python3
"""Problem 4.2: Bayesian Sensor Reasoning.

This module follows the uploaded worked solution and provides:
1) Part 1: P(D=1 | C=0) with base sensor
2) Part 2: P(D=1 | C=1) with base sensor
3) Part 3: Repeat with improved sensor
4) Part 4: Two-adjacent-square case P(D1=1 | C=0)

It returns both exact floating-point values and rounded values used in the writeup.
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


def _round4(value: float) -> float:
    """Round to 4 decimals to match the written deliverable format."""

    return round(value, 4)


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


def single_square_terms(
    prior_damage: float,
    sensor: SensorModel,
    creaking_observed: bool,
) -> dict[str, float]:
    """Return prior, likelihood, evidence, and posterior terms for one-square Bayes."""

    p_d = prior_damage
    p_not_d = 1.0 - p_d

    if creaking_observed:
        p_c_given_d = sensor.true_positive
        p_c_given_not_d = sensor.false_positive
        evidence = p_c_given_d * p_d + p_c_given_not_d * p_not_d
        numerator = p_c_given_d * p_d
        posterior = numerator / evidence
        return {
            "prior_damage": p_d,
            "likelihood_given_damage": p_c_given_d,
            "likelihood_given_no_damage": p_c_given_not_d,
            "evidence": evidence,
            "numerator": numerator,
            "posterior": posterior,
            "posterior_rounded": _round4(posterior),
        }

    p_not_c_given_d = 1.0 - sensor.true_positive
    p_not_c_given_not_d = 1.0 - sensor.false_positive
    evidence = p_not_c_given_d * p_d + p_not_c_given_not_d * p_not_d
    numerator = p_not_c_given_d * p_d
    posterior = numerator / evidence
    return {
        "prior_damage": p_d,
        "likelihood_given_damage": p_not_c_given_d,
        "likelihood_given_no_damage": p_not_c_given_not_d,
        "evidence": evidence,
        "numerator": numerator,
        "posterior": posterior,
        "posterior_rounded": _round4(posterior),
    }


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


def multisquare_part4_terms(prior_each: float, sensor: SensorModel) -> dict[str, float]:
    """Return intermediate terms for Part 4 in the same structure as the writeup."""

    p_at_least_one = probability_at_least_one_damaged(prior_each)
    p_none = 1.0 - p_at_least_one

    p_no_creak = (1.0 - sensor.true_positive) * p_at_least_one + (
        1.0 - sensor.false_positive
    ) * p_none

    # P(D1=1, C=0) = P(D1=1) * P(C=0 | D1=1) = prior_each * (1 - TP)
    numerator = prior_each * (1.0 - sensor.true_positive)
    posterior = numerator / p_no_creak

    return {
        "p_at_least_one": p_at_least_one,
        "p_none": p_none,
        "p_no_creak": p_no_creak,
        "numerator_d1_and_no_creak": numerator,
        "posterior": posterior,
        "posterior_rounded": _round4(posterior),
    }


def solve_problem_4_1() -> dict[str, float]:
    """Backwards-compatible helper returning exact posteriors."""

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


def solve_problem_4_2() -> dict[str, dict[str, float] | dict[str, dict[str, float]]]:
    """Return all parts with intermediate terms and rounded values."""

    part1 = single_square_terms(PRIOR_DAMAGE, BASE_SENSOR, creaking_observed=False)
    part2 = single_square_terms(PRIOR_DAMAGE, BASE_SENSOR, creaking_observed=True)
    part3_no_creak = single_square_terms(
        PRIOR_DAMAGE,
        NEW_SENSOR,
        creaking_observed=False,
    )
    part3_creak = single_square_terms(
        PRIOR_DAMAGE,
        NEW_SENSOR,
        creaking_observed=True,
    )
    part4 = multisquare_part4_terms(PRIOR_DAMAGE, BASE_SENSOR)

    return {
        "part1": part1,
        "part2": part2,
        "part3": {
            "no_creak": part3_no_creak,
            "creak": part3_creak,
        },
        "part4": part4,
    }


def main() -> None:
    """Print a compact summary matching the uploaded solution formatting."""

    result = solve_problem_4_2()
    print("Problem 4.2 Bayesian Sensor Reasoning")
    print("-" * 42)
    print(f"Part 1 P(D=1|C=0): {result['part1']['posterior_rounded']:.4f}")
    print(f"Part 2 P(D=1|C=1): {result['part2']['posterior_rounded']:.4f}")
    print(f"Part 3 no creak: {result['part3']['no_creak']['posterior_rounded']:.4f}")
    print(f"Part 3 creak: {result['part3']['creak']['posterior_rounded']:.4f}")
    print(f"Part 4 P(D1=1|C=0): {result['part4']['posterior_rounded']:.4f}")


if __name__ == "__main__":
    main()
