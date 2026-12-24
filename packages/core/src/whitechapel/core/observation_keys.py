"""The keys of the contract between a game's environment, the networks and the
trainer (core/turn_based_env.py writes them, agents/networks and train/ read
them). An observation is {OBSERVATION: the game's parts, ACTION_MASK: one
0/1 per action}; inside OBSERVATION, PRIVILEGED holds what only a critic may
read (GraphSpec.privileged). A side's info, once its episode is over, holds
EPISODE_END: an EpisodeEnd; after a step, it holds each part of the side's
reward the step paid: OUTCOME_REWARD, EVENT_REWARD and SHAPING."""

OBSERVATION = "observation"
ACTION_MASK = "action_mask"
PRIVILEGED = "privileged"
EPISODE_END = "episode_end"
# the parts of a step's reward in a side's info, each there when the step paid it
OUTCOME_REWARD = "outcome_reward"
EVENT_REWARD = "event_reward"
SHAPING = "shaping"
