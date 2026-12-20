# Gramly

Explore your Claude Code, Codex CLI, pi, OpenCode, Gemini CLI and Antigravity CLI usage, estimated emissions and costs in a local dashboard, or run `npx -y gramlyai statusline` inside Claude Code's `statusLine` setting.

On macOS or Linux, install Node.js 22+ and run

```sh
npx gramlyai
```

Python 3.11+ is optional for the dashboard: when `python3` is available Gramly uses the full Python estimator sidecar (supporting live grid API keys); when Python is absent (or with `npx gramlyai --js`) it falls back automatically to the built-in offline JS estimator (`docs/estimator.js`). Python 3.11+ is still required for the companion CLI subcommands (`statusline`, `mcp`, `label`).

Open the full private link printed in your terminal. Keep it private and use the new link after each restart. Press Ctrl+C to stop. Bun is included as an npm dependency.

Chat tools are limited to the startup project folder. Set `GRAMLY_WORKSPACE` to choose another project. Starting in your home directory or the filesystem root disables workspace chat.

Imported conversation text and settings persist in `~/.grams-per-token` after npm cache cleanup or uninstall. Keep this directory private. Chat requests go to your selected provider. Emissions are estimates.

[Full documentation](https://github.com/fiacrerougieux/grams-per-token)
