"""A traced game's decisions played again, each at its position
(telemetry/trace_positions.py), through a probe's context."""

from packages.telemetry.tests.probe_traces import toyContext
from whitechapel.telemetry.trace_positions import positions
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide


def test_a_games_positions_are_its_decisions_in_order_each_before_its_move():
    context = toyContext()
    row = context.trace.games[1]
    seen = [(p.decision, p.side, p.env.sideToMove(), p.env.legalActions()) for p in positions(context, row)]
    assert [(decision, side, toMove) for decision, side, toMove, _ in seen] == [
        (d, GAME.side(d.side), GAME.side(d.side)) for d in context.trace.decisionsOf(row)
    ]
    assert all(decision.action in legal for decision, _, _, legal in seen)


def test_a_sides_positions_are_its_own():
    context = toyContext()
    row = context.trace.games[0]
    chaser = [p.decision for p in positions(context, row, side=ToySide.chaser)]
    assert chaser == [d for d in context.trace.decisionsOf(row) if d.side == "chaser"]


def test_past_the_last_position_the_env_holds_the_last_steps_rewards():
    context = toyContext()
    row = context.trace.games[0]
    *_, last = positions(context, row)
    assert all(last.env.terminations.values())  # the generator ran the game to its end
    assert last.env.infos[GAME.side(row.winner)]["outcome_reward"] == 1.0
