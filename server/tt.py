from gymnasium import spaces
import numpy as np
import gymnasium.spaces.utils as su

sp = spaces.Dict(
    {
        "action_type": spaces.Discrete(2),  # noop or move
        "moveTo": spaces.Discrete(195),
    }
)
print(sp)
# print(sp.sample())

sp_fl = su.flatten_space(sp)
print(sp_fl)
# fl_sample = sp_fl.sample()
# print(fl_sample)
# print(su.unflatten(sp, fl_sample))

x = [0] * 197
x[173] = 1
x[1] = 1
# print(x)
#
print(su.unflatten(sp, x))
