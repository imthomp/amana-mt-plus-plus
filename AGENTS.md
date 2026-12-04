# Instructions for coding agents

- Follow BYU_ORC_AGENTS.md (cluster rules). Never use /tmp; scratch goes under ~/nobackup/archive/<project>/scratch_<task>/.
- Layout: importable logic in src/amanamt/, thin entry points in scripts/, sbatch files in slurm/ (submit from the repo root; job names AM_<desc>), tests in tests/. Start at notes/HANDOFF.md; layout and rules in README.md.
- Every bug fix gets a regression test. Run `pytest` and `uvx ruff check .` before committing.
- Run `~/tools/repokit/bin/repokit check .` before ending a session and drive errors to zero
  (justified exceptions go in repokit.toml with a reason).
- Paper numbers come from the project's SSOT stats JSON (results/proposal_stats.json, named in reportkit.toml) via generated macros, never hand-typed.
- Keep notes/HANDOFF.md CURRENT STATE and notes/research_log.md up to date.
- Commit and push; no AI attribution in commits.
