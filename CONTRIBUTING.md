# Contribution & Git Workflow Rules

This repository follows a branch-based Pull Request (PR) workflow to keep `main` tested and reproducible at all times.

## Branching & Pull Request Policy

1. **Protected `main` branch**: Direct commits to `main` are avoided. All code, configuration, and documentation updates go through a Pull Request targeting `main`.
2. **Work on `development` (or feature branches)**:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b development   # or: git checkout -b feat/<short-name>
   ```
3. **Local verification before pushing**:
   ```bash
   python -m py_compile src/*.py src/models/*.py tests/*.py
   python -m pytest -q
   ```
4. **Push and open a Pull Request**:
   ```bash
   git add <files>
   git commit -m "Describe the change concisely"
   git push -u origin development
   ```
   Open a Pull Request from `development` into `main` on GitHub (or via `gh pr create --base main --head development`).
5. **CI Gate**: Every Pull Request targeting `main` automatically runs [`.github/workflows/ci.yml`](file:///home/dilip_sahu/IITM/UQ-Trade/.github/workflows/ci.yml) (`py_compile`, `pytest -q`, and cached data/splits smoke checks). Merge the Pull Request only after all CI checks pass.
