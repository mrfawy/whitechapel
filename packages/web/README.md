# web

The React client of the game server (`packages/api`), built with npm, not part of the uv workspace. It has its own conventions.

- `make run-client` starts it on http://localhost:3000, next to `make run-server`; `make docker-up` runs both.
- `src/`: the app; `public/`: its static files.

How it fits with the other packages: [architecture](../../doc/architecture.md).
