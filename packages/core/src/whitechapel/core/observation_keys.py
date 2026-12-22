"""The keys of the contract between a game's environment, the networks and the
trainer (core/turn_based_env.py writes them, agents/networks and train/ read
them). An observation is {OBSERVATION: the game's parts, ACTION_MASK: one
0/1 per action}; inside OBSERVATION, PRIVILEGED holds what only a critic may
read (GraphSpec.privileged). A side's info after a step holds what each
reward term paid it there (OUTCOME_REWARD, EVENT_REWARD, SHAPING), and once its
episode is over EPISODE_END: an EpisodeEnd."""

OBSERVATION = "observation"
ACTION_MASK = "action_mask"
PRIVILEGED = "privileged"
EPISODE_END = "episode_end"
OUTCOME_REWARD = "outcome_reward"
EVENT_REWARD = "event_reward"
SHAPING = "shaping"  # also the one part of a potential a game doesn't split (TurnBasedEnv.potentialParts)
