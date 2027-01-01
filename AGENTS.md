# AGENTS.md

Instructions for coding agents, and for anyone who develops this repository.
[`README.md`](README.md) explains how to use the package.

## The repository

`msspy` is an unofficial Python port of the
[Marine Systems Simulator (MSS)](https://github.com/cybergalactic/MSS) of
Thor I. Fossen, written in MATLAB: models of ships, underwater and surface
vehicles, UAVs and snake robots, guidance, navigation and control, hydrodynamic
data, and the simulations, examples and demos that use them.

The goal is a faithful port. A function keeps the name, the arguments and the
numerical results of its MATLAB original. Where it cannot or should not, the
difference is written under "Differences from MATLAB" in the README.

| Path | Content |
|---|---|
| `msspy/library/` | Kinematics, waves, wind, currents, numerical methods, plotting |
| `msspy/gnc/` | Guidance, navigation and control |
| `msspy/craft/` | Vehicle models (`<kind>.py`), their simulations (`<kind>_sim.py`) and vessel data (`data/`) |
| `msspy/craft/__init__.py` | The command line of the simulations, examples and demos |
| `msspy/ins/` | Inertial navigation; its simulations are in `sim.py` |
| `msspy/hydro/` | Hydrodynamic vessel data, WAMIT import, GDF files, setup window |
| `msspy/fdi/` | Frequency-domain identification toolbox |
| `msspy/examples/`, `msspy/demos.py` | Ports of `mssExamples` and `mssDemos` |
| `msspy/__main__.py` | Entry point of `msspy` and `python -m msspy` |
| `upstream/MSS/` | The MATLAB original, a git submodule pinned to one commit |
| `porting.toml` | Each ported upstream file, its target and its git hash |
| `notebooks/` | The notebook to try online; the `package` workflow runs it |
| `docs/`, `.readthedocs.yaml` | The Sphinx documentation; `docs/api/` and `docs/guide/` are written by the build |
| `binder/`, `.devcontainer/` | The environments of Binder and GitHub Codespaces |
| `tests/golden/` | Octave scripts and the reference data that they record |
| `tests/toolbox/` | Reference data that needs a MATLAB toolbox; CI does not run its script |
| `tools/upstream_status.py` | Lists the upstream changes that affect the port |
| `tools/check_install.py` | Checks an installed wheel; the `package` workflow runs it |

## Set up

Python 3.11 or later. The package needs only NumPy and SciPy. Matplotlib is
optional, so import it only where a figure is drawn.

```bash
git clone --recurse-submodules https://github.com/Gjacquenot/MSSpy.git
```

```bash
cd MSSpy && python -m venv .venv && source .venv/bin/activate && pip install -e ".[test,lint,plot]"
```

In an existing clone without the submodule:

```bash
git submodule update --init
```

Optional system packages:

- GNU Octave, to record reference data.
- Tkinter and a display (`xvfb-run` on a headless machine), for the tests of the
  setup window. Without them those tests are skipped.

## Commands

| Task | Command |
|---|---|
| All tests, with coverage | `pytest` |
| All tests on a headless machine | `xvfb-run -a pytest` |
| One test file | `pytest --no-cov tests/test_kinematics.py` |
| Lint, and fix what can be fixed | `ruff check --fix` |
| Format | `ruff format` |
| Build the documentation | `sphinx-build -W -b html docs docs/_build/html` |
| Record the reference data | `octave-cli tests/golden/generate.m` |
| Compare with upstream | `python tools/upstream_status.py` |
| Try a program | `msspy SIMremus100 --no-display --basename out/remus` |
| Build the wheel | `python -m build`; see "Release a version" in the README |

Before a change is done, `ruff check`, `ruff format --check` and `pytest` pass.
CI runs them on Linux with Python 3.11 and 3.13 and fails below 90% coverage.
Its `golden` job records the reference data again with Octave and tests against
it. The `coverage` workflow replaces the `badges` branch with the value of the
README badge: do not commit to that branch.

## Code conventions

- Keep the MATLAB names (`Rzyx`, `W`, `l`). Ruff is configured to allow them.
- Every function has type hints. Lines are at most 88 characters.
- Vectors are 1-D NumPy arrays, multiple outputs are tuples, indices start at 0.
  MATLAB structures are dictionaries with the same field names.
- Functions compute and return data. They neither plot nor print, apart from the
  `display*` ones.
- `persistent` variables become a class with the name of the function.
- A function that draws random numbers takes a keyword argument `rng`.
- A bad argument raises `ValueError`; the command line prints its message.
- Docstrings use NumPy style. A ported function ends with the header of its
  MATLAB file, under `MATLAB documentation`, starting with
  ``From ``<upstream path>``:`` and writing `Original author:` for `Author:`.
  `tests/test_porting.py` checks it and lists the exceptions.

## Port a MATLAB function

1. Read the header of the file for a copyright or license notice: see
   [Licenses](#licenses).
2. Add calls of the original to the matching `tests/golden/generate_*.m`, then
   run `octave-cli tests/golden/generate.m` from the repository root. Commit the
   JSON files that it writes; never edit them by hand. Where the original draws
   random numbers, `tests/golden/stubs/` and `FakeRng` of
   `tests/golden_utils.py` give MATLAB and Python the same ones.
3. Write the Python function, with its docstring.
4. Test it against the recorded data with `load` and `assert_outputs` of
   `tests/golden_utils.py`.
5. Add it to `porting.toml`. The hash is given by:

   ```bash
   git -C upstream/MSS rev-parse HEAD:LIBRARY/kinematics/ssa.m
   ```

Never edit `upstream/MSS/`. If the original has a bug, keep the port correct,
test it, and describe the difference in the README.

## Add a simulation or an example

The command line finds these by name, and takes its options from the arguments
of the function and its help from the docstring, `Parameters` section included.

- A simulation is a public `SIMname` function in `msspy/craft/*_sim.py` or
  `msspy/ins/sim.py`. An example is an `exName` function in `msspy/examples/`.
  List a new module in `MODULES` of `msspy/__main__.py`.
- It returns a dictionary of results.
- Its figures are drawn by `plotSIMname` or `plotExName`, in the same module,
  with the arguments `(data, basename=None, display=True)`. Use `figures` of
  `msspy/library/plotting.py`.
- A program without figures is listed in `NO_FIGURES` of `tests/test_main.py`,
  and of `tests/test_example_plots.py` for an example.

## Follow upstream

The `upstream` workflow runs weekly and fails when a ported file has changed.

1. `git submodule update --remote upstream/MSS`
2. `octave-cli tests/golden/generate.m`, then `pytest`.
3. For each file that `python tools/upstream_status.py` lists, update the Python
   code and its `blob` in `porting.toml`.

## Documentation

Update it in the same change as the code.

- `README.md`: the table of contents follows the headings (checked by
  `tests/test_readme.py`). Outside code blocks, a module is a link named
  `msspy.x.y`. Keep the counts and "Status of the port" right.
- `MSSpy Quick Reference.md`: add new public functions.
- `notebooks/`: commit notebooks without their outputs.
- The documentation build runs the code of "Quick start" and of "Write a mission
  for an underwater vehicle" in the README to draw the pictures of its first page; the README
  shows them from the published site.
- Docstrings and the README are also built into the documentation, where a
  Sphinx warning fails CI. In a docstring, put code with `*` or `_` at the end of
  a word in double backticks.

## Licenses

The package is under the MIT license, like MSS. Do not add code under other
licenses, or translate code of MATLAB toolboxes.

## Do not commit

Figures and animations (`out/`, `*_anim.gif`), virtual environments, caches and
coverage reports.
