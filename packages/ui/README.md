# whitechapel-ui

The pygame board: watch two policies play, watch a traced game again (`make replay`, [telemetry](../../doc/telemetry.md)), or get suggestions while playing at a physical board (`make play`, settings in `config/play.toml`).

- `client/`: the client (`__main__.py`), its modes (`game_choice.py`; a replay's, `replay_choice.py`), panel, input and key bindings (`client/keys.toml`).
- `board_view.py` and the `*_layer.py` files: what the board draws; `images/`: its images.

How it fits with the other packages: [architecture](../../doc/architecture.md).
