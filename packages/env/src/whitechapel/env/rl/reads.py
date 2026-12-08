"""The optional parts of Whitechapel's environment a policy may read
(`core.policy.Policy.reads`): the env runs them only when someone reads them."""

BELIEF = "belief"  # the police belief tracker: ~12x slower with it on
