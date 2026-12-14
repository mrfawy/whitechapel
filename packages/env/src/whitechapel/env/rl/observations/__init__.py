"""Each side's observation (doc/rl-review.md R2, B8, R5): per-node feature
tables plus global features, all in [0, 1]. JackObservation holds only what a
Jack player sees; PoliceObservation the public record and the belief, with the
hidden truth apart for the police critic only. Both read the board's features
(BoardFeatures) and the columns both sides share (CommonFeatures).

The feature-name lists only size the spaces and name the columns for readers;
the real column order is the order the observations stack them in, kept equal to
the lists. That order and the privileged order are baked into every trained
network's weights: never reorder them."""
