# FitzHugh–Nagumo neuron

**Дослідження стійкості та керування імпульсною активністю нейрона на основі моделі ФіцГ'ю–Нагумо**

Командний проєкт із теорії систем і математичного моделювання. Дедлайн: **26 листопада 2026**.

## Команда
- **Рената:** математична модель, параметри, дані, базові симуляції (`model.py`, `simulation.py`).
- **Ася:** рівноваги, стійкість, біфуркації (`stability.py`, `bifurcation.py`).
- **Христина:** фазові портрети, зворотний зв'язок і керування (`phase_portraits.py`, `control.py`).

## Setup

Python 3.12+ recommended. In the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate using `.venv\Scripts\activate` instead. Select the resulting `.venv` Python interpreter in PyCharm.

Numerical experiments will use NumPy, SciPy (`solve_ivp` with RK45), and Matplotlib. The mathematical model and simulation scripts will be added after the team agrees on a single equation convention and parameter set.

## Repository layout
- `AGENTS.md` — shared instructions for Codex and contributors
- `data/` — experimental data notes and small, documented datasets; raw recordings are ignored
- `figures/` — generated plots for the report
- `report/` — LaTeX research report
- `slides/` — presentation
- `requirements.txt` — Python dependencies

## Collaboration
Work in feature branches: `renata/model-simulation`, `asya/stability`, `khrystyna/control`. Pull the latest changes from `main` before starting work and submit a pull request for review when a task is ready. Do not commit `.venv`, `.idea`, secrets or large raw datasets.

**Important:** All analytical and numerical modules must use the same equation form, current convention and parameters from `model.py`, once established.
