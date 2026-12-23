# Release notes and evidence boundary

- Source material: author-provided `LaTeX_Revised_v42_N500_R50.zip` (created 2026-12-23); numerical and source archives were extracted without altering the scientific algorithms.
- Simulation payload: `Data_Files/Simulation_Results_N500_R50.zip` from the source package. Five warning logs contained an identifiable local Windows home path; these paths were replaced with a neutral placeholder in the public-release copy at `results/raw/`. All numerical endpoints, code, configurations and execution manifests were preserved byte-for-byte. The original and public-release archive SHA-256 values are listed in the root README.
- Code under `code/` from that payload copied byte-for-byte. Source analysis utilities under `code/reproduce/` were copied from `Data_Files/` in the source package.
- Published `results/summaries/` were copied from the corresponding source package. Earlier exploratory landmark files were excluded because they are not needed for the current simulation analyses.
- Peak diagnostic archive and corrected summary were retained; the `project_dir` path in two config copies was replaced with a placeholder and the archive completion manifest updated with the new `config.json` hash. Numerical curves and diagnostics were unchanged. Use corrected values rather than the outdated raw-archive peak summaries.
- Original MIT and CC BY 4.0 license texts were preserved. No manuscript, copyright font files, cover letter, reviewer diffs, LaTeX build artifacts, or patient-level data are included.
- The current source does not provide the final PBC application fit script/configuration/results. Any PBC implementation reproducibility claim would require additional inputs and a new audit. The source paper data remain a separate source.
- Underlying raw-archive metadata note that the original 312-person historical Monte Carlo patient records are not included for bytewise historical comparison. This is an audit limit, not evidence of an error.
- Computing times are platform specific. Full model refitting was not performed in preparing this release.

This is a **simulation-oriented first reproducibility release**, not a claim that all analyses of the paper have a complete end-to-end executable workflow.
