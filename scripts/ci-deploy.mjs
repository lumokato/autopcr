#!/usr/bin/env node
// No third-party dependencies: the existing multica-ci runner already provides Node.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

export const COMPOSE_ID = 'rjd_dPj1zszfFF2ocA55v';
export const APP_NAME = 'autopcr-uk03-go8dtu';
// Image verified and deployed before this pipeline existed; also the rollback floor.
export const FALLBACK_IMAGE = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:002ab1c19cf1dfa04457ed04541cd560f11ec346a9c3364a2ea314fca2286927';
const REGISTRY = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:';
// Dokploy replaces every field it receives, so unrelated fields are echoed back unchanged.
export const PRESERVED_FIELDS = ['name', 'appName', 'description', 'composeFile', 'sourceType', 'composeType',
  'repository', 'owner', 'branch', 'customGitUrl', 'customGitBranch', 'composePath', 'autoDeploy',
  'createEnvFile', 'enableSubmodules', 'command', 'triggerType', 'suffix', 'randomize',
  'isolatedDeployment', 'isolatedDeploymentsVolume', 'environmentId'];

const requireThat = (condition, message) => { if (!condition) throw new Error(message); };
const digestOf = value => crypto.createHash('sha256').update(JSON.stringify(value ?? null)).digest('hex').slice(0, 16);
export const isImmutableImage = value => typeof value === 'string' && value.startsWith(REGISTRY) && /^[0-9a-f]{64}$/.test(value.slice(REGISTRY.length));

export function recordManifest(manifest, source, imageId, assetHash) {
  requireThat(/^[0-9a-f]{40}$/.test(source), 'Invalid source SHA');
  const descriptor = manifest.Descriptor;
  requireThat(descriptor?.platform?.architecture === 'arm64' && descriptor.platform.os === 'linux', 'Registry platform mismatch');
  requireThat(/^sha256:[0-9a-f]{64}$/.test(descriptor.digest || ''), 'Invalid registry digest');
  requireThat(manifest.SchemaV2Manifest?.config?.digest === imageId, 'Registry config differs from the verified local image');
  requireThat(/^[0-9a-f]{64}$/.test(assetHash), 'Invalid asset fingerprint');
  return { source_sha: source, image: REGISTRY + descriptor.digest.slice(7), image_config: imageId, assetmgr_sha256: assetHash };
}

export function envValue(text, key) {
  const matches = (text || '').split(/\r?\n/).filter(line => new RegExp(`^\\s*(?:export\\s+)?${key}\\s*=`).test(line));
  requireThat(matches.length <= 1, `Duplicate ${key}`);
  if (!matches.length) return undefined;
  return matches[0].split('=').slice(1).join('=').trim().replace(/^(['"])(.*)\1$/, '$2');
}

export function setEnv(text, values) {
  const keys = Object.keys(values);
  const rest = (text || '').split(/\r?\n/).filter(line => !keys.some(key => new RegExp(`^\\s*(?:export\\s+)?${key}\\s*=`).test(line)));
  while (rest.length && rest.at(-1) === '') rest.pop();
  return [...rest, ...Object.entries(values).map(([key, value]) => `${key}=${value}`), ''].join('\n');
}

// Refuses to write unless this is a main-ref run of the verified compose, then
// deploys by immutable digest and waits for Dokploy to report the new deployment.
export async function release({ env, receipt, request, rollback = false, now = Date.now, sleep = ms => new Promise(r => setTimeout(r, ms)), timeoutMs = 420000 }) {
  if (env.GITHUB_REF !== 'refs/heads/main') return { skipped: 'non-main ref' };
  if (!rollback) {
    requireThat(/^[0-9a-f]{40}$/.test(env.SOURCE_COMMIT || ''), 'Missing pushed SHA');
    requireThat(receipt?.source_sha === env.SOURCE_COMMIT, 'Receipt source differs from the pushed SHA');
    requireThat(isImmutableImage(receipt.image), 'Receipt must carry an immutable AutoPCR image');
  }
  // Dokploy's read procedures are tRPC GETs; writes below stay on the REST surface.
  const trpc = async (name, payload) => {
    const response = await request(`trpc/${name}?input=${encodeURIComponent(JSON.stringify({ json: payload }))}`);
    return response?.result?.data?.json;
  };
  const before = await request('compose.one?composeId=' + COMPOSE_ID);
  requireThat(before.composeId === COMPOSE_ID && before.appName === APP_NAME, 'Unexpected Dokploy compose');
  requireThat(before.sourceType === 'git' && before.customGitBranch === 'main' && before.composePath === './docker-compose.yaml', 'Dokploy git source changed');
  requireThat(before.composeStatus !== 'running', 'Another Dokploy deployment is running');
  const previous = envValue(before.env, 'AUTOPCR_IMAGE') || FALLBACK_IMAGE;
  const target = rollback ? envValue(before.env, 'AUTOPCR_PREVIOUS_IMAGE') : receipt.image;
  requireThat(isImmutableImage(previous), 'Current deployment image is not an immutable reference');
  requireThat(isImmutableImage(target), rollback ? 'No previous image recorded for rollback' : 'Target image is not immutable');

  const updated = setEnv(before.env, { AUTOPCR_IMAGE: target, AUTOPCR_PREVIOUS_IMAGE: previous });
  const body = { composeId: COMPOSE_ID };
  for (const field of PRESERVED_FIELDS) if (before[field] !== undefined && before[field] !== null) body[field] = before[field];
  body.env = updated;
  await request('compose.update', body);
  const saved = await request('compose.one?composeId=' + COMPOSE_ID);
  requireThat(saved.env === updated, 'Environment did not persist; deployment not requested');
  const drifted = PRESERVED_FIELDS.filter(field => digestOf(before[field]) !== digestOf(saved[field]));
  requireThat(!drifted.length, 'Dokploy update changed unrelated fields: ' + drifted.join(','));

  const containersBefore = await trpc('docker.getContainersByAppNameMatch', { appName: APP_NAME, appType: 'docker-compose' });
  const previousContainer = (containersBefore || []).find(c => c.state === 'running')?.containerId;
  const startedAt = now();
  await request('compose.deploy', {
    composeId: COMPOSE_ID,
    title: rollback ? 'AutoPCR rollback to ' + target.slice(-12) : 'AutoPCR deploy ' + receipt.source_sha,
    description: 'image=' + target,
  });
  const deadline = startedAt + timeoutMs;
  while (now() < deadline) {
    await sleep(10000);
    const state = await request('compose.one?composeId=' + COMPOSE_ID);
    const mine = (state.deployments || []).find(d => Date.parse(d.createdAt) >= startedAt);
    if (mine?.status === 'error') throw new Error('Dokploy deployment failed: ' + mine.deploymentId);
    if (mine?.status === 'done') {
      const containers = await trpc('docker.getContainersByAppNameMatch', { appName: APP_NAME, appType: 'docker-compose' });
      const running = (containers || []).find(c => c.state === 'running');
      requireThat(running, 'No running container after deployment');
      // A recreate is the observable proof that the new image reference reached compose:
      // an unchanged image would leave the container untouched.
      requireThat(running.containerId !== previousContainer, 'Container was not recreated; the new image reference did not reach compose');
      return { compose_id: COMPOSE_ID, image: target, previous_image: previous, deployment_id: mine.deploymentId, deployment_status: mine.status, container_id: running.containerId, source_sha: rollback ? null : receipt.source_sha };
    }
  }
  throw new Error('Dokploy deployment not confirmed within ' + timeoutMs + 'ms; inspect deployment state before retrying');
}

async function main() {
  const mode = process.argv[2];
  if (mode === 'record') {
    const [manifestFile, outputFile, source, imageId, assetHash] = process.argv.slice(3);
    const receipt = recordManifest(JSON.parse(fs.readFileSync(manifestFile, 'utf8')), source, imageId, assetHash);
    fs.writeFileSync(outputFile, JSON.stringify(receipt) + '\n', { mode: 0o600 });
    console.log(JSON.stringify(receipt));
    return;
  }
  requireThat(mode === 'deploy' || mode === 'rollback' || mode === 'preflight', 'Expected record, preflight, deploy or rollback');
  if (process.env.GITHUB_REF !== 'refs/heads/main') { console.log('Skip production deployment: non-main ref'); return; }
  const base = new URL(process.env.DOKPLOY_API_URL);
  requireThat(base.protocol === 'https:' && !base.username && !base.password && !base.search && !base.hash, 'Invalid Dokploy API URL');
  requireThat(process.env.DOKPLOY_API_KEY, 'Missing Dokploy API key');
  const request = async (path, payload) => {
    let response;
    try {
      response = await fetch(base.href.replace(/\/$/, '') + '/' + path, {
        method: payload === undefined ? 'GET' : 'POST',
        headers: { 'x-api-key': process.env.DOKPLOY_API_KEY, 'Content-Type': 'application/json' },
        body: payload === undefined ? undefined : JSON.stringify(payload),
        signal: AbortSignal.timeout(30000),
        redirect: 'error',
      });
    } catch {
      throw new Error(path.split('?')[0] + ' transport failed; read deployment state before retrying');
    }
    requireThat(response.ok, path.split('?')[0] + ' HTTP ' + response.status + '; read deployment state before retrying');
    return response.status === 204 ? null : response.json();
  };
  const rollback = mode === 'rollback';
  if (mode === 'preflight') {
    const state = await request('compose.one?composeId=' + COMPOSE_ID);
    requireThat(state.composeId === COMPOSE_ID && state.appName === APP_NAME && state.sourceType === 'git' && state.composePath === './docker-compose.yaml', 'Unexpected Dokploy compose');
    const containers = await request(`trpc/docker.getContainersByAppNameMatch?input=${encodeURIComponent(JSON.stringify({ json: { appName: APP_NAME, appType: 'docker-compose' } }))}`);
    requireThat(containers?.result?.data?.json, 'Container query returned no data');
    console.log(JSON.stringify({
      compose_id: COMPOSE_ID, status: state.composeStatus,
      current_image: envValue(state.env, 'AUTOPCR_IMAGE') || null,
      previous_image: envValue(state.env, 'AUTOPCR_PREVIOUS_IMAGE') || null,
      containers: containers.result.data.json.map(c => ({ containerId: c.containerId, state: c.state, status: c.status })),
    }));
    return;
  }
  const receipt = rollback ? {} : JSON.parse(fs.readFileSync(process.env.CI_IMAGE_RECEIPT, 'utf8'));
  console.log(JSON.stringify(await release({ env: process.env, receipt, request, rollback })));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
