# GitHub migration (LAB-209)

## Invariants and recovery

- Preserve every Forgejo main commit: GitHub `f0fa7480729544dd2551b8bf1f8ec7506475d733` was an ancestor of Forgejo `3fed6086bac0825557e58c86e4fe133e62717f2f` (0/76 divergence). Migration was a normal fast-forward push, without rewriting history. Forgejo remains intact.
- GitHub `lumokato/autopcr:main` is the sole source of new commits; local remote `forgejo` is archival. LAB-167 retains its original wakeup and backlog lifecycle.
- Production uses the existing Dokploy compose `rjd_dPj1zszfFF2ocA55v`, persistent data, CPU/memory limits and verified digest receipt. Production builds never run on UK03.
- GHCR supports only this repository's immutable image references. Harbor immutable references remain accepted for rollback; unrelated namespaces and mutable tags are rejected.
- PR checks have no production secrets. Releases are serialized, never cancelled while deploying, and require `AUTOPCR_RELEASE_ENABLED=true`, main, the owner repository, and an exact GitHub source match in Dokploy.

## Implementation choice

GitHub's previous workflow attempted amd64 builds, while the current Dockerfile intentionally builds arm64 only. It also called the obsolete deploy webhook. Replace it with an arm64 build and the existing receipt/config-verified Dokploy API release. Use a GitHub-hosted x86 runner to cross-build wheels and assets without running ARM code, retaining the existing pinned amd64 regctl. Publish to the existing public GHCR repository with the job-scoped GITHUB_TOKEN, rather than moving Harbor write credentials. The original Forgejo workflow is manual-only with publication disabled in the migrated source.

The original `DOKPLOY_AUTOPCR_DEPLOY_URL` secret is unused. It is retained, not rotated or removed.

## Validation commands

```
python3 -m compileall -q autopcr tests server.py
python3 scripts/test-ci-deploy.py -q
python3 scripts/test-ci-image.py -q
node --test scripts/test-ci-*.mjs scripts/test-github-migration.mjs
python3 -m unittest discover -s tests -q
# The last command needs pydantic; a minimal isolated check environment is sufficient.
actionlint -shellcheck= .github/workflows/build-and-deploy.yml
```

Local `uv sync --frozen --no-install-project --python 3.10` encountered cryptography 49 requiring OpenSSL headers on Intel macOS. No dependency/lock changes were made. Configuration tests ran with pydantic installed into this task's isolated Python 3.10 environment. Registry wire integration is opt-in and was skipped locally; real publication is verified by the main release job.

## Integration and production handoff

Review changes locally before publishing. PRs, pushes and merges do not trigger builds. This migration reuses existing images; a new image requires a documented need, successful local checks, and a fixed main revision. The workflow is dispatch-only with build_new_image=false by default. Its check job runs source tests; only the release job builds the image, once. Do not dispatch to validate rules, source links, connectivity or deployment permissions.

1. Retire the old Forgejo Actions release trigger for this archived repository through its native settings without deleting history or artifacts. Read current Dokploy compose and deployment/container state; confirm no active writer. Preserve the current confirmed/previous immutable images and all unrelated fields. Snapshot only necessary restoration information securely, never put env or credential-bearing Git URLs in comments.
2. Change only AutoPCR customGitUrl to `https://github.com/lumokato/autopcr.git` and autoDeploy to false (the verified CI API owns deployment). Retain sourceType=git, branch main, composePath, env, volumes and limits. Read back exact fields and prove a fresh GitHub source fetch in the actual deployment.
3. Repository secrets DOKPLOY_API_URL/API_KEY use the existing Dokploy identity. Confirm presence by names only; do not expose values. Set repository variable AUTOPCR_RELEASE_ENABLED=true after source readback. The GitHub workflow must be active (initial history-copy step temporarily disabled it to avoid running obsolete dual-architecture/webhook logic).
4. First inspect existing runs, logs and images. Reuse a suitable immutable image for migration. Only when a new image is genuinely required and all local prerequisites pass, dispatch Build and deploy once on fixed main with build_new_image=true. A failure requires log diagnosis before further action; do not retry to probe connectivity. Follow the existing Beijing 07:00 exclusion and restore only after 08:00. Read the immutable GHCR receipt, prove anonymous target digest pull from UK03/public registry, and check deployment done, runtime Image=config, revision=merged source, health, public account page and referenced JS.
5. On failure, retain the current working production instance, report exact stage and forward-fix. Rollback uses the previously verified Harbor digest/config via `node scripts/ci-deploy.mjs rollback`, not Watchtower. Never guess a digest or erase a recovery point.
6. Update Core's current deployment paragraph with actual verified GitHub source and runtime evidence; historical sections stay historical. Final QA checks both repository migration and GitHub main → image → Dokploy behavior.
