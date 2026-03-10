# bash-history-distiller

One-off heuristic distiller for `bash` history files, including current `~/.bash_history` plus archived Time Machine snapshots.

It produces:

- a **cleaned bash history file** written in a robust timestamped history format,
- a **Markdown audit report**, and
- an optional **JSON audit report**.

## Why this shape

The tool is intentionally conservative about file integrity and aggressive about noise reduction:

- **Integrity-first output**: every emitted history entry is written with an explicit `#<epoch>` timestamp line before it. That makes multi-line entry boundaries unambiguous for `bash` history import.
- **Exact dedupe**: commands are normalized by line ending and trailing whitespace before duplicate comparison; the newest surviving copy wins.
- **Low-value pruning**: trivial single-line commands, orphaned fragments, syntax-error entries, incomplete fragments, and multi-line `git commit -m` message blobs are dropped.
- **Similarity-group capping**: repetitive command families are normalized into templates and broader low-value operation families so they do not dominate the final history.
- **Stale variant pruning**: older version-shaped variants inside the same low-value operation family are dropped when a later command clearly supersedes them.
- **Auditability**: every drop is categorized; the audit report shows summary counts, capped template families, and representative dropped entries.

## Layout

```text
src/bash_history_distiller/
  __init__.py
  cli.py
  core.py
tests/
  test_distiller.py
```

## Requirements

- Python 3.12+
- `bash` available on `PATH`

No third-party Python dependencies are required.

## Usage

### Run directly from the repo

```bash
PYTHONPATH=src python -m bash_history_distiller.cli \
  ~/.bash_history \
  '/Volumes/Backup/*/Macintosh HD - Data/Users/'"$USER"'/.bash_history' \
  --output-history output/distilled.bash_history \
  --output-report output/distilled_audit.md \
  --output-report-json output/distilled_audit.json
```

### Install as a local tool

```bash
python -m pip install .

bash-history-distiller \
  ~/.bash_history \
  '/Volumes/Backup/*/Macintosh HD - Data/Users/'"$USER"'/.bash_history' \
  --output-history ./distilled.bash_history \
  --output-report ./distilled_audit.md \
  --output-report-json ./distilled_audit.json
```

## Recommended workflow

1. Run the distiller into a fresh output directory.
2. Inspect the Markdown audit report.
3. Sanity-check the new history file:
   ```bash
   bash -lc 'HISTFILE=/dev/null; set -o history; history -r ./distilled.bash_history; history | tail'
   ```
4. Keep the result as an archive, or import selected entries into your live shell history workflow.

## Heuristic rules

### Parsing and entry reconstruction

- If an input file already contains timestamped bash history entries, the tool preserves those entry boundaries.
- Timestamped entries are still validated heuristically, so stray JSON/object lines, progress bars, and pasted prose fragments are not blindly trusted as real commands.
- Otherwise, it incrementally accumulates physical lines and asks `bash -n` whether the candidate command is complete, still incomplete, or syntactically broken.
- Here-document EOF warnings are treated as incomplete entries, so heredocs stay grouped instead of being split into separate commands.
- If a single physical line has an unmatched quote or backtick and the following line already looks like a new top-level command, the malformed line is split off instead of letting later commands accidentally close it.
- If an incomplete buffer starts with an obvious continuation fragment such as a dangling closing quote or block terminator, that fragment is peeled off so later valid commands can still be recovered.
- If a non-timestamped buffer stays incomplete for an implausibly large span, the parser resynchronizes so one broken fragment does not absorb the rest of the file.
- Residual incomplete buffers at end-of-file are emitted into analysis and then filtered as incomplete fragments.

### Drop classes

The default heuristics drop entries when they appear to be:

- exact duplicates of a newer surviving entry,
- syntax errors,
- incomplete fragments,
- orphan quote fragments,
- structured-data fragments and terminal progress/output lines,
- bullet-like continuation fragments,
- pasted prose / commit-message body fragments,
- trivial daily commands such as very short `cd`/`ls`-style commands,
- malformed multi-line `git commit` message blobs,
- similar repetitive template families beyond the retention cap,
- repetitive long command scaffolds with the same executable/subcommand and option shape beyond the retention cap,
- broader low-value operation families beyond the retention cap,
- stale version-shaped variants superseded by a later command,
- near-duplicates where the later copy is effectively the same command.

### Similarity templates and low-value operation families

Tokens are abstracted into categories such as:

- `<ID>` for long opaque tokens,
- `<NUM>` for numeric tokens,
- `<PATH>` for path-like tokens,
- `<URL>` for URLs,
- `<ATOM>` / `<STR>` for long variable-looking payloads.

This lets the tool group repetitive commands without hardcoding specific programs.

For longer parameter-heavy commands, it also builds a broader command scaffold from the normalized executable/subcommand plus the option-flag shape. That helps collapse repetitive runs even when short prompt text or one-off operands would otherwise create distinct templates.

For broader cleanup, the distiller also uses generic low-value operation cues such as:

- universal low-value or transient commands like `ls`, `rm`, `which`, `man`,
- common low-value verbs like `info`, `show`, `search`, `remove`, `checkout`, `version`, and
- explicit in-place edit flags like `--in-place`.

That broader pass is limited to single-line commands without shell operators, so pipelines like `pip list | grep ...` are not collapsed by the operation-family cap. More constructive versioned commands are handled separately by the stale-variant pruning pass instead of the broader head cap.

## Running tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Known limitations

- This is a **heuristic** distiller, not a perfect shell parser.
- It intentionally prefers robust output and noise removal over exact semantic preservation of every malformed original command.
- Very domain-specific “useful but short” commands may still be filtered and may require threshold tuning.
- Similarity-group capping is still heuristic; if a repetitive family is actually important, increase `--keep-recent-per-template` or `--similarity-group-min-count`.
