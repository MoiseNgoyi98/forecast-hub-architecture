# ADR 0012: Command pattern and one command-line interface

- Status: accepted
- Date: 2026-11-28

## Context

Every action of the project was a script of its own (15 scripts, 3,684 lines,
`00_baseline.md`): each parsed its own options, configured logging, wired the
adapters and, in the largest ones, held the business logic (audit problem P6).
Batches (tuning grid, seeds, ablation, final refit) start each training run
in a new process, because PyTorch and LightGBM load two OpenMP runtimes that
crash together. They did so by calling `scripts/train.py` from
`src/interfaces/launch.py`, so an entry point of the source tree depended on
the path of a script.

## Decision

- **Command**: an action is a class with a `name`, a `help` line, its options
  (`add_arguments`) and `run(args) -> int` (`src/interfaces/commands/base.py`).
  Commands are registered by name in a `Registry` (ADR 0006) with the
  `@register` decorator; `src/interfaces/commands/__init__.py` imports each
  command module so that it registers itself.
- **One interface**: `python -m src.interfaces.cli <command> [options]`
  (`src/interfaces/cli.py`) builds one argparse sub-command per registered
  command, `--list` prints them, and every run logs the command, its options,
  its duration and its exit code. Logging is configured once, with the format
  the scripts used.
- **Lazy imports**: a command imports its use cases and adapters inside `run`.
  Listing the commands or printing their help loads neither PyTorch nor
  LightGBM (tested in a fresh interpreter), and a training run loads only the
  framework of its model.
- **RunLauncher port**: starting a training run is a port
  (`RunLauncher.launch(TrainingRun)`, `src/domain/ports.py`); a `TrainingRun`
  (`src/domain/experiment.py`) holds the model, group, seed, run name,
  overrides, results directory and the official flag. The adapter
  `SubprocessLauncher` (`src/infrastructure/process_launcher.py`) runs
  `python -m src.interfaces.cli train` with the same options as before, from
  the project root; the composition root provides it (`run_launcher()`). The
  adapter names the interface module in a command line, not in an import, so
  the layer contract is unaffected.
- The first command is `train` (the body of `scripts/train.py`, moved
  unchanged); the other actions follow, one use case and one command each.
  The scripts stay as wrappers that call their command, so the commands of
  the documentation keep working.

## Alternatives considered

- **One function per action in a dispatch dictionary**: no place for the
  options of an action next to its code; a new action edits the dictionary.
- **Click or Typer**: a new dependency for what argparse already does; the
  decorators would also import every command's dependencies at start-up
  unless written with the same care.
- **Keep the scripts and only move their logic**: fifteen option parsers and
  logging set-ups stay, and the batches keep depending on a script path.
- **Run training in the batch process**: breaks the one-runtime-per-process
  rule above.

## Consequences

- A new action is one command class; the interface, `--list` and the logging
  need no change.
- The batches depend on the `RunLauncher` port; tests replace it instead of
  patching `subprocess` in the scripts (the golden outputs refuse every launch
  through it).
- The launched command line is checked against the parser of `train`: what
  the launcher writes is what the command reads.
- Two names reach one action while the wrappers exist (`scripts/train.py` and
  `cli train`); the wrappers hold no logic.
