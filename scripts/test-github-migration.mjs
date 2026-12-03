import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { isImmutableImage } from './ci-deploy.mjs';
import { run } from './ci-registry.mjs';

test('migration keeps both verified registry recovery paths and rejects unrelated images', () => {
  for (const repository of ['ghcr.io/lumokato/autopcr', 'docker.at.lineskys.com:2678/multica/autopcr']) {
    assert(isImmutableImage(repository + '@sha256:' + 'a'.repeat(64)));
    assert(!isImmutableImage(repository + ':latest'));
  }
  for (const repository of ['ghcr.io/other/autopcr', 'ghcr.io/lumokato/autopcr-extra', 'example.com/multica/autopcr']) {
    assert(!isImmutableImage(repository + '@sha256:' + 'a'.repeat(64)));
  }
});

test('publication rejects foreign namespaces before executing any command', async () => {
  for (const repository of ['ghcr.io/multica/autopcr', 'docker.at.lineskys.com:2678/lumokato/autopcr', 'example.com/multica/autopcr']) {
    await assert.rejects(run('publish', repository + ':' + 'a'.repeat(12), '', {
      env: { SOURCE_COMMIT: 'a'.repeat(40) },
      exec() { throw new Error('must not execute'); },
    }), /Invalid AutoPCR|Unexpected AutoPCR/);
  }
});

test('GitHub owns release; pull requests carry no production credentials', () => {
  const workflow = fs.readFileSync(new URL('../.github/workflows/build-and-deploy.yml', import.meta.url), 'utf8');
  const [check, release] = workflow.split('  release:');
  assert(!/^  (pull_request|push):/m.test(workflow));
  assert(check.includes('workflow_dispatch:'));
  assert(check.includes('default: false'));
  assert(check.includes('inputs.build_new_image'));
  assert(!check.includes('docker buildx build'));
  assert(check.includes('REQUESTED_SHA: ${{ inputs.source_sha }}'));
  assert(check.includes('test "$REQUESTED_SHA" = "$GITHUB_SHA"'));
  assert(release.includes('bash scripts/ci-image.sh'));
  assert(!check.includes('secrets.'));
  assert(release.includes("vars.AUTOPCR_RELEASE_ENABLED == 'true'"));
  assert(release.includes("github.event_name == 'workflow_dispatch' && inputs.build_new_image"));
  assert(release.includes('cancel-in-progress: false'));
  assert(release.includes('IMAGE_REPOSITORY: ghcr.io/lumokato/autopcr'));
  assert(release.includes("AUTOPCR_DEPLOY: 'false'"));
  assert(!workflow.includes('secrets.DOKPLOY'));
  assert(!workflow.includes('ci-deploy.mjs preflight'));
  assert(!workflow.includes('DOKPLOY_CONNECT_ADDRESS'));
  assert(!workflow.includes('DOKPLOY_AUTOPCR_DEPLOY_URL'));
  const archived = fs.readFileSync(new URL('../.forgejo/workflows/build.yml', import.meta.url), 'utf8');
  assert(!/^  push:/m.test(archived));
  assert(archived.includes('if: ${{ false }}'));
});
