# deep-learning-toolkit — Claude Context

## Repo Purpose
Public GitHub repo of small deep learning experiments that run on a laptop.
Companion resource for the @k5kc YouTube/TikTok/Instagram channel and its written notes.
Prompts, agents and tools for language models belong in `ai-toolkit`, not here.

## Folder Format
One folder per topic at the top level:
- `README.md` — H1 title, one-line hook, ## Works With, ## Run (with real output), ## Best For
- one short script with a docstring that lists the run steps
- run with `uv` — each script carries a PEP 723 inline `# /// script` block with its deps
- the default run takes about a minute at most on a laptop CPU, with no download of a model
- only paste output that the script really printed

Add every new folder to the table in the main `README.md`.

## Git Workflow
- Commit and push directly to `main`, unless asked otherwise.
- Commit as the `k5kc-team` git identity (set in this repo's local git config).

## License
MIT
