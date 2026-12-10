# Instructions for coding agents

- Follow BYU_ORC_AGENTS.md (cluster rules; local symlink). Never use /tmp; scratch goes under ~/nobackup/archive/<project>/scratch_<task>/.
- This repo is PUBLIC. Notes, handoffs, the research log, the proposal and anything mentioning correspondence or feedback go in `private/` (gitignored, local only, not under version control). Start at `private/notes/HANDOFF.md`. Never `git add -f` anything under `private/`.
- Layout: importable logic in src/amanamt/, thin entry points in scripts/, sbatch files in slurm/ (submit from the repo root; job names AM_<desc>), tests in tests/.
- Every bug fix gets a regression test. Run `pytest` and `uvx ruff check .` before committing.
- Run `~/tools/repokit/bin/repokit check .` before ending a session and drive errors to zero
  (justified exceptions go in repokit.toml with a reason).
- Paper numbers come from the SSOT stats JSON (results/proposal_stats.json, named in reportkit.toml) via generated macros, never hand-typed.
- Keep private/notes/HANDOFF.md CURRENT STATE and private/notes/research_log.md up to date (local files; nothing to commit).
- Commit and push; no AI attribution in commits.
