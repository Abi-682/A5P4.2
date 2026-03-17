"""Tests for Problem 4.1 Bayesian Sensor Reasoning."""

from pathlib import Path
import sys

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from problem_4_2_bayesian_sensor_reasoning import (
    BASE_SENSOR,
    NEW_SENSOR,
    PRIOR_DAMAGE,
    multisquare_part4_terms,
    posterior_d1_given_no_creak_multisquare,
    posterior_damage_given_creak_observation,
    probability_at_least_one_damaged,
    solve_problem_4_1,
    solve_problem_4_2,
    single_square_terms,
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


def test_part1_uploaded_solution_terms() -> None:
    terms = single_square_terms(PRIOR_DAMAGE, BASE_SENSOR, creaking_observed=False)
    assert terms["evidence"] == pytest.approx(0.8045)
    assert terms["numerator"] == pytest.approx(0.0225)
    assert terms["posterior_rounded"] == pytest.approx(0.0280)


def test_part2_uploaded_solution_terms() -> None:
    terms = single_square_terms(PRIOR_DAMAGE, BASE_SENSOR, creaking_observed=True)
    assert terms["evidence"] == pytest.approx(0.1955)
    assert terms["numerator"] == pytest.approx(0.1275)
    assert terms["posterior_rounded"] == pytest.approx(0.6522)


def test_part3_uploaded_solution_terms() -> None:
    no_creak = single_square_terms(PRIOR_DAMAGE, NEW_SENSOR, creaking_observed=False)
    creak = single_square_terms(PRIOR_DAMAGE, NEW_SENSOR, creaking_observed=True)
    assert no_creak["evidence"] == pytest.approx(0.8405)
    assert no_creak["posterior_rounded"] == pytest.approx(0.0089)
    assert creak["evidence"] == pytest.approx(0.1595)
    assert creak["posterior_rounded"] == pytest.approx(0.8934)


def test_part4_uploaded_solution_terms() -> None:
    terms = multisquare_part4_terms(PRIOR_DAMAGE, BASE_SENSOR)
    assert terms["p_at_least_one"] == pytest.approx(0.2775)
    assert terms["p_no_creak"] == pytest.approx(0.706325)
    assert terms["numerator_d1_and_no_creak"] == pytest.approx(0.0225)
    assert terms["posterior_rounded"] == pytest.approx(0.0319)


def test_solver_contains_all_parts() -> None:
    result = solve_problem_4_1()
    assert set(result) == {
        "part1_base_no_creak",
        "part2_base_creak",
        "part3_new_no_creak",
        "part3_new_creak",
        "part4_multisquare_d1_given_no_creak",
    }


def test_problem_4_2_solver_shape() -> None:
    result = solve_problem_4_2()
    assert set(result) == {"part1", "part2", "part3", "part4"}
