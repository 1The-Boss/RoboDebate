import pytest

from backend.scenario import generate_scenario
from demo.scenario_selection import generate_random_scenario


def test_random_scenario_retries_until_map_differs_from_previous():
    previous = generate_scenario(21)
    seeds = iter((21, 22))

    scenario = generate_random_scenario(previous["grid"], seed_factory=lambda _: next(seeds))

    assert scenario["seed"] == 22
    assert scenario["grid"] != previous["grid"]


def test_random_scenario_respects_requested_size_and_density():
    scenario = generate_random_scenario(rows=12, cols=16, density=0.1, seed_factory=lambda _: 5)

    assert (scenario["rows"], scenario["cols"]) == (12, 16)
    assert scenario["density"] == pytest.approx(0.1)
    assert scenario["scenario_id"] == "s5-12x16-d10"


def test_random_scenario_reports_failure_if_it_cannot_make_a_new_map():
    previous = generate_scenario(21)

    with pytest.raises(RuntimeError, match="different from the previous run"):
        generate_random_scenario(previous["grid"], seed_factory=lambda _: 21)
