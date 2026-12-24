"""The probes by name (telemetry/probe_registry.py) and what every probe has
(telemetry/probe.py): its name, its question, its settings read like a
command's options, and the fields every result starts with."""

import pytest

from packages.telemetry.tests.fakes import Decisions, DecisionsOptions, Games, fakeProbes
from packages.telemetry.tests.probe_traces import toyContext
from whitechapel.telemetry.no_options import NoOptions


def test_a_probe_is_found_by_the_name_it_registers_under_and_knows_it():
    probes = fakeProbes()
    assert probes.probe("decisions") is Decisions and probes.probe("games") is Games
    assert Decisions.name == "decisions"
    assert probes.names() == ["decisions", "games"]


def test_an_unknown_probe_is_refused_naming_the_registered_ones():
    with pytest.raises(ValueError, match="no probe 'nope'; the registered ones are decisions, games"):
        fakeProbes().probe("nope")


def test_a_name_is_taken_once():
    probes = fakeProbes()
    with pytest.raises(ValueError, match="a probe is already registered as 'games'"):
        probes.register("games")(Decisions)


def test_its_question_is_its_docstrings_first_paragraph_on_one_line():
    assert Decisions.question() == "How many decisions each side makes per game."


def test_its_settings_are_read_like_options_the_others_at_their_defaults():
    probe = Decisions.withSettings(["--sides", "runner", "chaser", "--per", "2"])
    assert probe.settings == DecisionsOptions(sides=["runner", "chaser"], per=2)
    assert Decisions.withSettings([]).settings == DecisionsOptions()
    assert Games.withSettings([]).settings == NoOptions()


@pytest.mark.parametrize(
    ("probe", "arguments", "message"),
    [
        (Decisions, ["--side", "runner"], r"probe decisions has no setting side \(its settings: sides, per\)"),
        (Games, ["--per=2"], r"probe games has no setting per \(it has no settings\)"),
        (Decisions, ["--per", "two"], "probe decisions: argument --per: invalid int value: 'two'"),
    ],
)
def test_a_setting_it_hasnt_or_a_value_it_refuses_is_a_value_error(probe, arguments, message):
    fakeProbes()  # names the probes
    with pytest.raises(ValueError, match=message):
        probe.withSettings(arguments)


def test_settings_of_another_class_are_refused():
    with pytest.raises(ValueError, match="settings are a DecisionsOptions"):
        Decisions(NoOptions())


def test_a_result_starts_with_its_probe_its_settings_and_its_trace():
    fakeProbes()
    result = Decisions(DecisionsOptions(sides=["runner"])).measure(toyContext("eval-7"))
    assert (result.probe, result.settings, result.trace, result.game, result.gameVersion) == (
        "decisions",
        {"sides": ["runner"], "per": 1},
        "eval-7",
        "toy",
        1,
    )
