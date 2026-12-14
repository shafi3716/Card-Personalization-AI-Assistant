# Git workflow

## Branches

| Branch | Purpose | Who writes to it |
|---|---|---|
| `main` | Stable, released code. Only changes through a merge request from `develop`. | Nobody directly: merge requests only |
| `develop` | Daily work. All commits go here. | The team |

```
develop  ──●──●──●──●──●──●──●──
                 \           \
            MR    \      MR   \
main     ──────────●───────────●──
```

- **Work on `develop`.** Commit and push there.
- **Never commit or push directly to `main`.**
- When `develop` is stable and tested, open a **merge request from `develop` into `main`**.

## Daily work

```bash
git checkout develop
git pull                       # get the latest changes first

# ... make changes ...

git status                     # check what changed; look for files that must not be committed
git add <files>                # add specific files, not "git add ." without checking
git commit -m "Add hybrid keyword search to search_articles"
git push origin develop
```

## Merge request: `develop` → `main`

1. Make sure `develop` is pushed and up to date.
2. Run the checks in [development.md](development.md#testing-changes): the syntax check, the search questions, and one end-to-end chat.
3. Open a merge request with **source `develop`** and **target `main`**.
4. In the description, list what changed and how it was tested. If the change needs a rebuild (for example after editing the PDF cleaning or chunking), say "delete `kb_store/` after pulling".
5. After review, merge it. **Do not delete `develop`** after the merge; it is a permanent branch.

## Commit messages

- One line in the imperative mood, under about 72 characters: `Fix header removal for roman-numeral pages`, not `fixed stuff`.
- Add a blank line and a short body when the *why* isn't obvious.
- **No `Co-Authored-By` lines and no other AI attribution trailers** (e.g. "Generated with ..."), in commits or merge request descriptions. This applies to commits written with Claude Code too.

Example:

```
Skip PDF pages shorter than 60 characters

Blank pages ("THIS PAGE IS INTENTIONALLY LEFT BLANK") were being
indexed as chunks and showing up in search results.
```

## Never commit

| File / folder | Why |
|---|---|
| `.env` | Contains `GROQ_API_KEY` |
| `kb_store/` | Generated Chroma database; rebuilt from `docs/` |
| `llm_messages.log` | Generated; contains full conversations and spec text |
| `.venv/`, `__pycache__/` | Local environment and build files |
| `docs/*.pdf` | Spec PDFs are confidential (e.g. "UPI Confidential") |

These are all in `.gitignore`. Check `git status` before every commit anyway.

Because the PDFs are not in Git, a fresh clone has an empty `docs/` folder. Get the spec PDFs from the team's shared location, copy them into `docs/`, and start the app to build the index.

## Repository

- Remote: `https://github.com/shafi3716/Card-Personalization-AI-Assistant.git` (GitHub, so merge requests are called **pull requests** there)
- `main` started with a single "first commit" (empty `README.md`). All project code was added on `develop`.

### Getting started on a new machine

```bash
git clone https://github.com/shafi3716/Card-Personalization-AI-Assistant.git
cd Card-Personalization-AI-Assistant
git checkout develop
uv sync
# copy .env.example to .env and add GROQ_API_KEY; copy the spec PDFs into docs/
uv run python main.py
```

### Recommended GitHub settings

- **Protect `main`** (Settings → Branches): require a pull request before merging, so nobody can push directly.
- **Make `develop` the default branch** (Settings → General), so clones and new pull requests start from it.
