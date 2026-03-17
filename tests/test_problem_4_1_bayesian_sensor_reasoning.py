"""Tests for Problem 4.1 Bayesian Sensor Reasoning."""

from pathlib import Path
import sys

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from problem_4_1_bayesian_sensor_reasoning import (
    BASE_SENSOR,
    NEW_SENSOR,
    PRIOR_DAMAGE,
    posterior_d1_given_no_creak_multisquare,
    posterior_damage_given_creak_observation,
    probability_at_least_one_damaged,
    solve_problem_4_1,
)


def test_probability_at_least_one_damaged() -> None:
    assert probability_at_least_one_damaged(0.15) == pytest.approx(0.2775)


def test_part1_base_sensor_no_creak() -> None:
    value = posterior_damage_given_creak_observation(PRIOR_DAMAGE, BASE_SENSOR, False)
    assert value == pytest.approx(0.02796768178993164)


def test_part2_base_sensor_creak() -> None:
    value = posterior_damage_given_creak_observation(PRIOR_DAMAGE, BASE_SENSOR, True)
    assert value == pytest.approx(0.6521739130434783)


def test_part3_new_sensor_no_creak() -> None:
    value = posterior_damage_given_creak_observation(PRIOR_DAMAGE, NEW_SENSOR, False)
    assert value == pytest.approx(0.008923259964306967)


def test_part3_new_sensor_creak() -> None:
    value = posterior_damage_given_creak_observation(PRIOR_DAMAGE, NEW_SENSOR, True)
    assert value == pytest.approx(0.8934169278996866)


def test_part4_multisquare_d1_given_no_creak() -> None:
    value = posterior_d1_given_no_creak_multisquare(PRIOR_DAMAGE, BASE_SENSOR)
    assert value == pytest.approx(0.0318550242452129)


def test_solver_contains_all_parts() -> None:
    result = solve_problem_4_1()
    assert set(result) == {
        "part1_base_no_creak",
        "part2_base_creak",
        "part3_new_no_creak",
        "part3_new_creak",
        "part4_multisquare_d1_given_no_creak",
    }
