# PRML-Reproduction

Implementations and reproducible figures from _Pattern Recognition and Machine
Learning_.

## Setup

For normal development, install versions allowed by pyproject.toml:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

For an environment matching the tested dependency versions, use the lock file:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]' -c requirements.lock.txt
```

## Development

Install the development tools and the Git hook once:

```bash
python -m pip install -e '.[test,dev]'
pre-commit install
```

After that, every `git commit` runs these checks on the staged files:

- [Ruff](https://docs.astral.sh/ruff/) lints the code (errors, likely bugs,
  import order, outdated syntax) and formats it. Its settings are under
  `[tool.ruff]` in `pyproject.toml`.
- [interrogate](https://interrogate.readthedocs.io/) requires a docstring on
  every public module, class, function and method in `src/prml/`. Private
  helpers (`_name`), `__init__` and other dunder methods are exempt; constructor
  parameters belong in the class docstring. It runs only when a file under
  `src/prml/` is staged, and lists any missing docstrings by name and line. Its
  settings are under `[tool.interrogate]` in `pyproject.toml`.
- Basic file checks: trailing whitespace, final newlines, valid YAML and TOML,
  large files, merge-conflict markers, and leftover debugger calls.

If a hook fixes a file, the commit stops so you can review the change; stage
the file and commit again. To check the whole repository at any time:

```bash
pre-commit run --all-files
```

To see docstring coverage file by file:

```bash
interrogate -v src/prml
```

The Ruff and interrogate versions are pinned in two places, `pyproject.toml`
and `.pre-commit-config.yaml`; update both together.

### Continuous integration

GitHub Actions runs `.github/workflows/ci.yml` on every pull request and on
every push to `main`. Results appear on the pull request and in the
repository's **Actions** tab.

| Job                       | What it runs                                                                                     |
| ------------------------- | ------------------------------------------------------------------------------------------------ |
| `pre-commit`              | `pre-commit run --all-files`, the same hooks as the local Git hook                               |
| `test (3.9, locked)`      | Tests and every chapter's figure scripts with the exact versions in `requirements.lock.txt`      |
| `test (3.12, latest)`     | The same, with the newest dependency versions `pyproject.toml` allows, to catch breaking changes |

To reproduce a failing job locally, run the same commands from the repository
root:

```bash
pre-commit run --all-files
python -m pytest
python -m chapters.ch08 all
```

## Reproduce a figure

Run figure scripts from the repository root. Configuration lives in the matching
file under `configs/`, and generated images are grouped by chapter under
`outputs/figures/chXX/`.

```bash
python -m chapters.ch01 all
python -m chapters.ch02 all
python -m chapters.ch03 all
python -m chapters.ch04 all
python -m chapters.ch08 all
```

## Layout

- `src/prml/`: reusable distributions, models, and utilities
- `chapters/`: scripts and chapter notes
- `configs/`: reproducibility parameters for each experiment
- `outputs/`: generated figures and numerical results
