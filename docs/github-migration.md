# GitHub image publication and managed deployment

## Fixed boundaries

GitHub `lumokato/autopcr:main` contains all Forgejo history. Forgejo is archived; its images remain recovery points. Production is Dokploy compose `rjd_dPj1zszfFF2ocA55v` with GitHub source, main branch and `./docker-compose.yaml`. Keep persistent volumes, limits and confirmed/previous image/config pairs unchanged until a verified deployment completes.

Complete related changes locally, resolve known failures, and run affected checks before one unified delivery. Do not push fragments to observe CI. Inspect triggers before every remote write. Migration/link changes reuse suitable images; a new release requires a matching fixed source revision or a genuinely necessary new image. Never infer account suspension causes.

## Resolved transport design

GitHub-hosted runners cannot reach the private Dokploy hostname. Pinning the public address changed the observed timeout into HTTP 403 because the existing management boundary denies GitHub's shared egress. Keep that boundary intact: no public API exception, self-hosted public-PR runner, tailnet enrollment or credentials expansion.

GitHub Actions publishes an immutable GHCR image and uploads its receipt. It never receives Dokploy secrets or calls Dokploy. An existing authorized operations agent on the Mac management network downloads that exact run's receipt, verifies the source/config/digest, and invokes the existing Dokploy release script. This separates image publication from deployment without introducing a new service or automatic trigger. Read-only `ci-deploy.mjs preflight` from the Mac has succeeded against the exact GitHub source and live container.

## Image build policy

The workflow has only workflow_dispatch. `build_new_image` defaults false. PR, push, merge and tag have no automatic build trigger. The check job runs source tests; only the publication job calls ci-image.sh, building once. AUTOPCR_DEPLOY=false prevents it from contacting Dokploy; the legacy default remains true for existing controlled script consumers.

Before dispatch, verify local changes/configuration/tests, current main SHA, existing runs and matching registry images. If a matching usable image exists, reuse its verified receipt. Otherwise the designated operations owner enables AUTOPCR_RELEASE_ENABLED and dispatches main once with build_new_image=true and source_sha set to the exact verified main SHA. A failure is diagnosed from existing logs before any further execution. Never dispatch to probe connectivity, permissions, links or rules.

## Local verification

```
python3 scripts/test-ci-image.py -q
python3 scripts/test-ci-deploy.py -q
node --test scripts/test-ci-*.mjs scripts/test-github-migration.mjs
actionlint -shellcheck= .github/workflows/build-and-deploy.yml
bash -n scripts/ci-image.sh
```

Tests inject Docker/API fixtures and do not publish images or deploy production. Registry wire testing is opt-in and reports its skip explicitly.

## Operations handoff

1. Re-read fixed main, current runs, Dokploy state and the exclusive writer. Compare the image source revision with the exact intended release; historical October GHCR images or the existing 3fed608 Harbor image do not represent a newer source SHA.
2. Reuse a verified matching image, or build the necessary fixed release once. Download `autopcr-image-receipt` from that exact run with gh run download. Confirm receipt.source_sha equals the selected main, immutable GHCR reference belongs to this repository, manifest config and arm64 platform match, and the image is anonymously pullable from UK03. Do not fabricate a receipt from an unverified tag.
3. From the authorized Mac network, inject the existing Dokploy API identity through the vault loader (never print values). Set GITHUB_REF=refs/heads/main, SOURCE_COMMIT to the fixed SHA, CI_IMAGE_RECEIPT to the downloaded receipt, and DOKPLOY_EXPECTED_GIT_URL=https://github.com/lumokato/autopcr.git. Run `node scripts/ci-deploy.mjs preflight`, then `node scripts/ci-deploy.mjs deploy`. No DOKPLOY_CONNECT_ADDRESS override is required on this network.
4. Respect the Beijing 07:00 exclusion before deployment; if in that window, operations retains responsibility with a real once-only continuation after 08:00. Never build on the production host.
5. Read deployment done, runtime Image equal to receipt.image_config, OCI revision equal to selected source, health/restarts, public /daily/account and its actual JavaScript asset. Source, image and process are separate checks. Preserve the previous confirmed image/config as recovery; use the existing rollback script if necessary.
6. Update Core current deployment facts and hand to independent QA. Keep the workflow build-only and management boundary unchanged. Remove stale mandatory rebuild instructions from maintenance handoffs; future releases follow the same necessity check and managed deployment split.
