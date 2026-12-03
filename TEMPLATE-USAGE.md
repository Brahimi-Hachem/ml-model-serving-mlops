# Using this template

1. Copy the folder (not a git clone): `Copy-Item -Recurse repo-template ..\my-new-repo`
2. In the copy, rename `src/project_name/` to your package name (snake_case) and replace `project_name` / `project-name` in `pyproject.toml`, `tests/`, `README.md`.
3. Fill the README sections; replace `OWNER` in the CI badge with your GitHub username.
4. `./tasks.ps1 setup` then `./tasks.ps1 test`.
5. Add data download script in `data/`, at least 3 real tests, then `git init` and commit in several meaningful steps.
6. Check: no secrets, no local paths, no SGA data; data licence stated.
