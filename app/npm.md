# Gramly

Explore usage from 16 local coding tools, estimated emissions and costs in a local dashboard, or run `npx -y gramlyai statusline` inside Claude Code's `statusLine` setting.

On macOS or Linux, install Node.js 22+ and run

```sh
npx gramlyai
```

The dashboard uses the Python estimator when Python 3.11+ is available. Without Python, or with `npx gramlyai --js`, it uses JavaScript and annual grid averages. Live grid keys and the companion CLI commands (`statusline`, `mcp`, `label`) require Python 3.11+.

**After upgrading**, reimport sessions previously estimated with JavaScript to apply the corrections to embodied grams, meter energy and grid weighting. The importer checks for changes to the estimator and your custom model sizes even if the log is unchanged.

Open the full private link printed in your terminal. Keep it private and use the new link after each restart. Press Ctrl+C to stop. Bun is included as an npm dependency.

Open **Import** to scan local sources or select a Cursor CSV or OpenTelemetry JSON / JSONL export. New sources retain usage metadata only. Usage coverage shows session totals separately when individual calls cannot be estimated. Reimport older sessions for daily accounting.

Chat is off until you choose a project folder, for example `GRAMLY_WORKSPACE=~/code/my-project npx gramlyai`. Your home directory and the filesystem root are refused. Chat can only change files in that folder, and never Gramly's own files.

API keys you save in the dashboard go to `~/.pi/agent/auth.json`, which the pi coding agent also uses. They stay there after you uninstall Gramly, so remove them in the dashboard first if you no longer need them.

Import saves usage only (token counts, times, models, project names and file paths) unless you tick **Also save the text of my conversations**. You can delete one session, or all saved text, from the Sessions page. Text imported by earlier versions stays until you delete it. Chats and traces run through the dashboard are still saved with their text. Data and settings persist in `~/.grams-per-token` after npm cache cleanup or uninstall. Keep this directory private. Chat requests go to your selected provider. Emissions are estimates.

[Full documentation](https://github.com/fiacrerougieux/gramly)
