"""Each side's view of a game: what the side may know under the rules, the one
thing an actor's representation reads (core/actor_representation.py), so a
representation can't use what its side can't see. PublicView is what everyone
at the table knows; PoliceView adds the police's belief, built from it alone;
JackView adds what only Jack knows: where he is and where his hideout is."""
