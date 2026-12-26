"""Each side's own observation, from its view (env/rl/views/): per-node feature
tables plus global features, all in [0, 1]. JackObservation holds only what a
Jack player sees; PoliceObservation the public record and the belief. Both
read the board's features (BoardFeatures) and the columns both sides share
(CommonFeatures). The police's hidden truth is their critic's
(env/rl/representations/police_critic.py).

The feature-name lists only size the spaces and name the columns for readers;
the real column order is the order the observations stack them in, kept equal to
the lists. That order is baked into every trained
network's weights: never reorder them."""
