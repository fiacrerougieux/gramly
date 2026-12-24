# Gramly

Explore usage from 16 local coding tools, estimated emissions and costs in a local dashboard, or run `npx -y gramlyai statusline` inside Claude Code's `statusLine` setting.

On macOS or Linux, install Node.js 22+ and run

```sh
npx gramlyai
```

Python 3.11+ is optional for the dashboard: when `python3` is available Gramly uses the full Python estimator sidecar (supporting live grid API keys); when Python is absent (or with `npx gramlyai --js`) it falls back automatically to the built-in offline JS estimator (`docs/estimator.js`). Python 3.11+ is still required for the companion CLI subcommands (`statusline`, `mcp`, `label`).

Open the full private link printed in your terminal. Keep it private and use the new link after each restart. Press Ctrl+C to stop. Bun is included as an npm dependency.

Open **Import** to scan local sources or select a Cursor CSV or OpenTelemetry JSON / JSONL export. New sources retain usage metadata only. Usage coverage shows session totals separately when individual calls cannot be estimated. Reimport older sessions for daily accounting.

Chat tools are limited to the startup project folder. Set `GRAMLY_WORKSPACE` to choose another project. Starting in your home directory or the filesystem root disables workspace chat.

Import saves usage only (token counts, times, models, project names and file paths) unless you tick **Also save the text of my conversations**. You can delete one session, or all saved text, from the Sessions page. Text imported by earlier versions stays until you delete it. Chats and traces run through the dashboard are still saved with their text. Data and settings persist in `~/.grams-per-token` after npm cache cleanup or uninstall. Keep this directory private. Chat requests go to your selected provider. Emissions are estimates.

[Full documentation](https://github.com/fiacrerougieux/gramly)
