"""The `probe` command and the probes that know no game (doc/telemetry.md,
"Probes"). The framework they plug into is telemetry's (Probe, PROBES,
ProbeResult, ProbeContext), without torch; this package brings the context
that makes checkpoints into players, and the probes that ask networks.
Nothing in the trainer runs them: they are run by hand.

    trace_context.py     TraceContext: a trace, its game, and players by agents.makePolicy
    learner.py           Learner: the side a trace measures, and its player
    trained_player.py    trainedPlayer: a spec's network, or why a bot won't do
    run_rewards.py       runRewards: the reward settings a learner's run played with
    kinds.py             Kinds: decisions of each kind per game, per side (KindsResult)
    moved.py             Moved: how far the learner moved from its start network (MovedResult)
    agreement.py         Agreement: how often the learner plays each player's move
                         (AgreementOptions, AgreementResult)
    rewards.py           Rewards: each side's reward per game by its parts (RewardParts, RewardsResult)
    critic.py            Critic: how much of the learner's returns its critic explains (CriticResult)
    first_probes.py      the module that registers them (this package's entry point)
    probe_command.py     the `probe` command (uv run probe <name> <path>)
    folder_probing.py    FolderProbing: probes on every trace below a folder
    probe_listing.py     the command's text: the probes, a trace's answer, a folder's lines
"""
