"""Who acts (env/components/track/actor_type.py)."""

import pytest

from whitechapel.env.components.track.actor_type import OFFICERS, ActorType, officersBefore


def test_the_officers_are_numbered_one_to_five_in_the_order_they_act():
    assert [officer.number for officer in OFFICERS] == [1, 2, 3, 4, 5]
    assert officersBefore(ActorType.police_3) == (ActorType.police_1, ActorType.police_2)


def test_jack_has_no_officers_number():
    with pytest.raises(ValueError, match="no officer"):
        _ = ActorType.jack.number
