# AGENTS.md — FitzHugh–Nagumo neuron project

## Context
- Course: Theory of Systems and Mathematical Modeling (Applied Mathematics).
- Topic (approved): **Study of stability and control of neuronal impulse activity using the FitzHugh–Nagumo model**.
- Team: Renata, Asya, Khrystyna. Deadline: **26 November 2026**.
- Programming language: **Python**. Research report: **LaTeX, 15–20 pages**. Team presentation and reproducible numerical demo.
- Keep mathematical notation and Python identifiers consistent.

## Language and Communication
- Communicate with each team member in **Ukrainian by default**. Switch to **English for an individual team member when they request it**, without changing the default language for the others.
- Write explanations, mathematical derivations, interpretations, and LaTeX report sections in Ukrainian by default, unless a team member explicitly requests English for their own materials.
- Use English for Python identifiers, filenames, code comments, and Git commit messages.
- Keep mathematical notation consistent across all modules.
- Do not translate established technical terms when doing so would introduce ambiguity.

## Project source documents (priority)
- `docs/team_plan.md` is the **complete approved division of responsibilities**, expected outputs, and cross-team dependencies (without daily milestones). Read it before work and do not reassign tasks unilaterally.
- `docs/project_requirements.md` is a **reading guide** summarizing the course brief and grading rubric; do not treat it as a full substitute for the original PDF.
- Original PDFs are named `docs/team_plan.pdf` and `docs/project_requirements.pdf` once uploaded to the repository. When present, refer to them for exact source text. Do not claim these PDFs exist without verifying the files.
- Priority for academic requirements: original course brief; for task ownership: approved team plan. If there is uncertainty, surface it rather than silently changing scope.

## Team ownership and deliverables
**Renata — model, data, baseline simulation**
- Explain neuronal spikes and the meanings of state variables `v`, `w`, applied current `I`, and model parameters.
- Give the exact ODE system, assumptions, limitations, and explain its dimensionless form.
- Establish local smoothness/Lipschitz continuity and mathematically justify trajectory boundedness (dissipativity); do not infer global results from plots.
- Find scientific sources for parameter choices and obtain one experimental trace from the Allen Cell Types Database. Document what can and cannot be compared to the reduced model, including scale/units.
- Own `model.py` (equations and parameter definitions) and `simulation.py` (RK45 simulations and resting/spiking plots); provide 2–3 figures and report text.

**Asya — stability and bifurcations**
- Solve equilibrium equations; derive Jacobian, characteristic polynomial and eigenvalues; classify equilibria versus `I`.
- Investigate Hopf-bifurcation candidates, verify the relevant conditions including transversality, and compute the first Lyapunov coefficient if feasible.
- Own `stability.py`, `bifurcation.py`, 2–3 figures and report text.

**Khrystyna — phase portraits and feedback control**
- Draw `(v,w)` phase portraits, nullclines, equilibrium points, and compare values of `I`.
- Use `I` as a control input; investigate local stabilization of an unstable equilibrium with a documented feedback law such as `I(t) = I0 - k (v(t) - v_star)`.
- Compare uncontrolled/controlled dynamics for several gains; assess amplitude, settling time and parameter sensitivity.
- Own `phase_portraits.py`, `control.py`, 3–4 figures and report text.

All three members independently verify their mathematics and code, explain figures, write their LaTeX sections, and prepare 2–3 slides with ~3 minutes of speaking.

## Shared mathematical contract — critical
- **Do not silently choose or change an equation variant, signs, time scaling, parameter values, initial conditions, or input-current convention.** Agree on one dimensionless FitzHugh–Nagumo convention and cite the source before writing dependent analyses.
- `model.py` is the **single source of truth** for the right-hand side and agreed parameters. All other code should import it instead of duplicating equations.
- The interface proposed for coordination is `fitzhugh_nagumo_rhs(t, state, current, params)`, where `state = [v, w]`; confirm this signature with the team before dependent files are written.
- Give units if comparing experimental voltages/time to dimensionless `v,w,t`. Do not imply that modeled `v` equals measured membrane voltage without calibration.
- Do **not** assume positivity of `v,w` or positive-quadrant invariance as in population models: these neuron state variables may be signed.
- Clearly distinguish theorems/analytical results from numerical observations, hypotheses, and physiological interpretations.

## Code and reproducibility
- Prefer standard Python and `numpy`, `scipy`, `matplotlib`; use `scipy.integrate.solve_ivp(..., method="RK45")` for the baseline simulation.
- Keep modules importable: computation in functions and script execution inside `if __name__ == "__main__":`.
- Avoid hard-coded absolute filesystem paths, machine-specific settings, credentials, and unnecessary third-party dependencies.
- Check integrator success, disclose simulation interval/initial conditions/parameter values/solver tolerances, and label every plot (variables, units or 'dimensionless', legend).
- Save generated figures in `figures/` with descriptive names and explain the observed regimes.
- Keep `data/` for manageable, redistributable examples and data source notes. Do not commit large Allen data files, private data or downloaded binary recordings without explicit agreement.
- Maintain a `requirements.txt` for reproducible Python dependencies. The local `.venv/`, `.idea/`, and generated caches should not be committed.

## LaTeX and Overleaf workflow
- The modular report template is in `report/`: `main.tex`, `preamble.tex`, `references.bib`, and `sections/*.tex`.
- The **final report will be assembled in Overleaf**, while Renata may prepare her section in PyCharm with Codex.
- Asya edits `report/sections/asya.tex`; Khrystyna edits `report/sections/khrystyna.tex`; Renata edits `report/sections/renata.tex`. The team coordinates the introduction, conclusions and bibliography.
- Teammates can deliver their individual `.tex` files, associated figures, and BibTeX entries to Renata for integration. Do not insert separate document preambles into individual sections.
- For consistent formatting, only modify `report/preamble.tex` and `report/main.tex` after team agreement. Use XeLaTeX in Overleaf.
- The template contains placeholders, not research findings. Do not present placeholders as validated model results.

## Collaboration and reporting
- `main` is the integrated version. Develop separately, for example in `renata/model-simulation`, `asya/stability`, and `khrystyna/control`; submit pull requests and review before merging.
- Respect team file ownership: explain proposed cross-module changes before editing another member's part.
- There are **no daily sub-deadlines or required work pace** for individuals; the joint submission deadline is 26 November 2026.
- **Dependencies:** Renata first confirms equations, parameter convention and `model.py` interface; Asya and Khrystyna can prepare methods in parallel but must use this agreed model for final outputs. Khrystyna needs Asya's equilibrium/stability findings to select and validate the unstable target for feedback control. Renata's Allen recording is independent and does not block the analytical or control modules. Integrate report and figures after cross-checking results.
- For the authoritative dependencies (instead of a day-by-day schedule), follow `docs/team_plan.md`.
- Confirm consistency across mathematics, numerical methods, plots and LaTeX; cite scientific and dataset sources and note genuine limitations.
- If a mathematical or computational assumption is missing, ask or explicitly flag it rather than inventing a definitive result.
