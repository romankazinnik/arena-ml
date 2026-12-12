# Public release gate

Build a fresh Git repository from the sanitized release tree, **not** from an installed Arena directory, personal recovery archive, prior conversations or an existing Git history. The package contains only source, examples with public task descriptions, synthetic generators, tests and documentation. Generated datasets, predictions, caches, private problems, actual experiment reports and credentials are outside the source tree.

Run `python3 tests/audit_public.py` on the source tree. It checks common credential patterns, absolute personal paths, unsafe symlinks, runtime directories and forbidden artifact extensions. A regex scan is defense-in-depth, not proof that no secret exists. Inspect every staged file with `git status --short` and `git diff --cached`, and use an independent secret scanner if available. Recheck third-party redistribution rights, competition terms, all public metrics and license obligations. Preserve the inherited MIT license and public copyright notice; do not relicense third-party material without permission. The public author attribution is the only deliberately retained identifying text.

When Mac and Ubuntu acceptance checks have passed, a possible workflow is:

```sh
python3 tests/audit_public.py
git init
git add .
git diff --cached --stat
git status --short
```

Review the staged tree before committing or adding a public remote. Never force-add ignored files or commit runtime results. New releases should be made from reviewed source, not from the machine installation. Git history must be scanned if you later add commits from another repository. No publication, credentials, or repository creation is performed by this package.
