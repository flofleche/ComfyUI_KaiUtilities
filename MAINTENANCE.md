# MAINTENANCE — fork personnel de ComfyUI_KaiUtilities

Ce dépôt est un **fork** de [`kenyonxu/ComfyUI_KaiUtilities`](https://github.com/kenyonxu/ComfyUI_KaiUtilities) (upstream « Kai »).

## Layout (une seule copie éditable)

```
C:\Users\flofl\Desktop\VS_Projects\ComfyUI_KaiUtilities   ← clone canonique (édition, commits, IDE)
        │  jonction Windows (mklink /J)
        ▼
D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_KaiUtilities   ← vu par ComfyUI
```

- Le clone canonique vit dans `VS_Projects`. **Ne jamais cloner une deuxième copie** dans `custom_nodes` (drift garanti) : `custom_nodes/ComfyUI_KaiUtilities` est une jonction vers `VS_Projects`.
- Recréer la jonction si besoin :
  ```bat
  cmd /c "mklink /J \"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_KaiUtilities\" \"C:\Users\flofl\Desktop\VS_Projects\ComfyUI_KaiUtilities\""
  ```
- Après toute édition dans `VS_Projects`, recharger l'UI ComfyUI (les fichiers frontend sont servis depuis la jonction).

## Remotes

| remote    | URL                                                        | rôle                          |
|-----------|------------------------------------------------------------|-------------------------------|
| `origin`  | `https://github.com/flofleche/ComfyUI_KaiUtilities.git`    | ce fork (push du travail)     |
| `upstream`| `https://github.com/kenyonxu/ComfyUI_KaiUtilities.git`     | projet Kai initial (lecture)  |

```bash
git remote add upstream https://github.com/kenyonxu/ComfyUI_KaiUtilities.git   # une seule fois
```

## Créer le fork sur GitHub (une seule fois)

Le bouton **Fork** sur `github.com/kenyonxu/ComfyUI_KaiUtilities` (la création de fork via l'API GitHub App est refusée, 403).
Puis premier push depuis le clone canonique :

```bash
git push -u origin master
```

## Synchroniser avec l'upstream (routine)

```bash
git fetch upstream
git checkout master
git merge upstream/master        # ou: git rebase upstream/master
# résoudre les conflits si besoin, puis:
git push origin master
```

## Workflow de développement

1. `git checkout -b feat/<sujet>` (ou `fix/`, `chore/`)
2. développer dans `VS_Projects/ComfyUI_KaiUtilities`
3. tests : `python -m pytest tests/ -q` (voir ci-dessous)
4. commit avec préfixe conventionnel : `feat: ...`, `fix: ...`, `chore: ...`
5. `git push -u origin feat/<sujet>`, puis merge dans `master` (PR ou merge local)

## Tests

```bash
cd C:\Users\flofl\Desktop\VS_Projects\ComfyUI_KaiUtilities
python -m pytest tests/ -q
```

`tests/conftest.py` rend la suite autonome : si les modules ComfyUI (`folder_paths`, `nodes`, `server`)
ne sont pas importables (hors checkout ComfyUI), des stubs minimaux sont installés ; dans ComfyUI, les vrais modules sont utilisés.

## À ne PAS commiter

- `cache/` (cache runtime Civitai) et `config.json` (config locale) — déjà dans `.gitignore`.
- Artefacts d'outils (ex. fichiers `nul` produits par `bun build --outfile /dev/null` sous Windows).

## Contribuer à l'upstream (optionnel)

```bash
git fetch upstream
git checkout -b fix/<sujet> upstream/master
# ... commit ...
git push origin fix/<sujet>
# puis Pull Request sur github.com/kenyonxu/ComfyUI_KaiUtilities (base: master, head: flofleche:fix/<sujet>)
```
