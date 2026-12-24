"""A config's [probes] section read into ready probes (telemetry/probes_section.py):
the active ones with their tables' settings, and an unknown name or setting
refused, anywhere in it, as the file loads."""

import pytest

from packages.telemetry.tests.fakes import DecisionsOptions, fakeProbes
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.probes_section import probesFrom, probesOf


def test_the_active_probes_come_in_order_with_their_tables_settings():
    section = {"active": ["decisions", "games"], "decisions": {"sides": ["runner"], "per": 2}}
    probes = probesOf(section, probes=fakeProbes())
    assert [probe.name for probe in probes] == ["decisions", "games"]
    assert [probe.settings for probe in probes] == [DecisionsOptions(sides=["runner"], per=2), NoOptions()]


def test_a_probe_without_a_table_takes_its_defaults():
    (decisions,) = probesOf({"active": ["decisions"]}, probes=fakeProbes())
    assert decisions.settings == DecisionsOptions()


def test_a_table_of_a_probe_not_active_doesnt_run():
    probes = probesOf({"active": ["games"], "decisions": {"per": 3}}, probes=fakeProbes())
    assert [probe.name for probe in probes] == ["games"]


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"active": ["games", "nope"]}, "no probe 'nope'; the registered ones are decisions, games"),
        ({"active": ["games"], "nope": {}}, "no probe 'nope'"),
        ({"active": ["decisions"], "decisions": {"sidez": ["runner"]}}, "probe decisions has no setting sidez"),
        ({"active": ["games"], "games": {"per": 3}}, r"probe games has no setting per \(it has no settings\)"),
        ({"active": ["games"], "decisions": {"per": "two"}}, "invalid int value: 'two'"),
        ({"active": "games"}, r"\[probes\] active is a list of probe names"),
        ({"active": ["games"], "per": 3}, r"\[probes\] holds active and a table per probe"),
    ],
)
def test_an_unknown_probe_or_setting_is_refused_anywhere_in_the_section(section, message):
    with pytest.raises(ValueError, match=message):
        probesOf(section, probes=fakeProbes())


def test_a_file_is_read_by_its_probes_section(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('game = "toy"\n\n[probes]\nactive = ["decisions"]\n\n[probes.decisions]\nper = 4\n')
    (decisions,) = probesFrom(config, probes=fakeProbes())
    assert decisions.settings == DecisionsOptions(per=4)


def test_a_file_without_a_probes_section_is_refused(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('game = "toy"\n')
    with pytest.raises(ValueError, match=r"run.toml has no \[probes\] section"):
        probesFrom(config, probes=fakeProbes())
