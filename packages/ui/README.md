# whitechapel-ui

The pygame board: watch two policies play, or get suggestions while playing at a physical board (`make play`, settings in `config/play.toml`).

- `client/`: the client (`__main__.py`), its modes, panel, input and key bindings (`client/keys.toml`).
- `board_view.py` and the `*_layer.py` files: what the board draws; `images/`: its images.

How it fits with the other packages: [architecture](../../doc/architecture.md).
