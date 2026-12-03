#!/usr/bin/env node
// No third-party dependencies: the existing multica-ci runner already provides Node.
import fs from 'node:fs';
import { lookup } from 'node:dns/promises';
import { execFileSync } from 'node:child_process';
import { isIP } from 'node:net';
import { request as httpsRequest } from 'node:https';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

export const COMPOSE_ID = 'rjd_dPj1zszfFF2ocA55v';
export const APP_NAME = 'autopcr-uk03-go8dtu';
export const SERVICE = 'autopcr';
// Registry digest verified and running before this pipeline existed; also the recovery floor.
export const FALLBACK_IMAGE = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:002ab1c19cf1dfa04457ed04541cd560f11ec346a9c3364a2ea314fca2286927';
const IMAGE_REPOSITORIES = ['docker.at.lineskys.com:2678/multica/autopcr', 'ghcr.io/lumokato/autopcr'];
// Manifest config of FALLBACK_IMAGE; verified by container inspect on the production service
// on 2026-11-13. A registry digest and this config are different identifiers and never compare.
export const FALLBACK_CONFIG = 'sha256:d7d7e0553fd671416450b68dce67c6a0916bdca22189963645a7cfaf037ca747';
// Dokploy replaces every field it receives, so unrelated fields are echoed back unchanged.
export const PRESERVED_FIELDS = ['name', 'appName', 'description', 'composeFile', 'sourceType', 'composeType',
  'repository', 'owner', 'branch', 'customGitUrl', 'customGitBranch', 'composePath', 'autoDeploy',
  'createEnvFile', 'enableSubmodules', 'command', 'triggerType', 'suffix', 'randomize',
  'isolatedDeployment', 'isolatedDeploymentsVolume', 'environmentId'];

const requireThat = (condition, message) => { if (!condition) throw new Error(message); };
const digestOf = value => crypto.createHash('sha256').update(JSON.stringify(value ?? null)).digest('hex').slice(0, 16);
export const isImmutableImage = value => typeof value === 'string' && IMAGE_REPOSITORIES.some(repository => value.startsWith(repository + '@sha256:') && /^[0-9a-f]{64}$/.test(value.slice(repository.length + 8)));

// docker manifest inspect reports SchemaV2Manifest for Docker media types and
// OCIManifest for OCI ones; both carry the same config descriptor.
function manifestConfigDigest(manifest) {
  const digests = [manifest?.SchemaV2Manifest?.config?.digest, manifest?.OCIManifest?.config?.digest]
    .filter(value => value !== undefined);
  requireThat(digests.length > 0, 'Registry manifest carries no config descriptor');
  requireThat(digests.every(value => value === digests[0]), 'Registry manifest config descriptors disagree');
  requireThat(typeof digests[0] === 'string' && /^sha256:[0-9a-f]{64}$/.test(digests[0]), 'Invalid registry config digest');
  return digests[0];
}

export function recordManifest(manifest, source, imageId, assetHash, repository = IMAGE_REPOSITORIES[0]) {
  requireThat(IMAGE_REPOSITORIES.includes(repository), 'Unexpected image repository');
  requireThat(/^[0-9a-f]{40}$/.test(source), 'Invalid source SHA');
  const descriptor = manifest.Descriptor;
  requireThat(descriptor?.platform?.architecture === 'arm64' && descriptor.platform.os === 'linux', 'Registry platform mismatch');
  requireThat(/^sha256:[0-9a-f]{64}$/.test(descriptor.digest || ''), 'Invalid registry digest');
  requireThat(manifestConfigDigest(manifest) === imageId, 'Registry config differs from the verified local image');
  requireThat(/^[0-9a-f]{64}$/.test(assetHash), 'Invalid asset fingerprint');
  return { source_sha: source, image: repository + '@' + descriptor.digest, image_config: imageId, assetmgr_sha256: assetHash };
}

export function envValue(text, key) {
  const matches = (text || '').split(/\r?\n/).filter(line => new RegExp(`^\\s*(?:export\\s+)?${key}\\s*=`).test(line));
  requireThat(matches.length <= 1, `Duplicate ${key}`);
  if (!matches.length) return undefined;
  return matches[0].split('=').slice(1).join('=').trim().replace(/^(['"])(.*)\1$/, '$2');
}

export function setEnv(text, values) {
  const keys = Object.keys(values).filter(key => values[key] !== undefined);
  const rest = (text || '').split(/\r?\n/).filter(line => !keys.some(key => new RegExp(`^\\s*(?:export\\s+)?${key}\\s*=`).test(line)));
  while (rest.length && rest.at(-1) === '') rest.pop();
  return [...rest, ...keys.map(key => `${key}=${values[key]}`), ''].join('\n');
}

// Deployment output is free text and may echo a clone URL or an auth header, so every
// failure path goes through the same redaction before anything reaches CI output.
export function redact(text) {
  return String(text || '')
    .replace(/(\b[a-z][a-z0-9+.-]*:\/\/)[^\s/@]+@/gi, '$1***@')
    .replace(/([?&](?:token|access_token|api_key|apikey|auth|password|passwd|secret|key)=)[^&\s]+/gi, '$1***')
    .replace(/(\b(?:authorization|x-api-key|proxy-authorization)\s*[:=]\s*)(?:(?:basic|bearer)\s+)?\S+/gi, '$1***')
    .replace(/(\bbearer\s+)[A-Za-z0-9._~+/=-]+/gi, '$1***')
    .replace(/(\bbasic\s+)[A-Za-z0-9+/=]{8,}/gi, '$1***');
}

// Fixed categories only; no free text is emitted for the category itself.
export function failureCategories(text) {
  const value = String(text || '');
  const labels = [];
  if (/unauthori[sz]ed|action:\s*pull|no basic auth credentials/i.test(value)) labels.push('unauthorized');
  if (/denied|forbidden|permission/i.test(value)) labels.push('denied');
  if (/error|failed|no such image|manifest unknown/i.test(value)) labels.push('failed');
  if (/not found/i.test(value)) labels.push('not found');
  return [...new Set(labels)];
}

async function failureDetail(trpc, deployment) {
  const stored = String(deployment.errorMessage || '').trim();
  let detail = stored;
  if (!detail) {
    try {
      const log = await trpc('deployment.readLogs', { deploymentId: deployment.deploymentId });
      detail = String(log || '').split(/\r?\n/)
        .filter(line => /error|unauthorized|denied|failed|no such/i.test(line))
        .map(line => line.trim()).filter(Boolean).slice(-2).join(' | ');
    } catch {
      detail = '';
    }
  }
  const labels = failureCategories(detail + ' ' + stored);
  const safe = redact(detail).slice(0, 300);
  const parts = [];
  if (labels.length) parts.push('category: ' + labels.join(','));
  if (safe) parts.push('detail: ' + safe);
  return parts.length ? ' — ' + parts.join('; ') : ' — no diagnostic detail';
}

// Writes env and rereads it; an unverified write never counts as done.
async function persistEnv({ request, before, env }) {
  const body = { composeId: COMPOSE_ID };
  for (const field of PRESERVED_FIELDS) if (before[field] !== undefined && before[field] !== null) body[field] = before[field];
  body.env = env;
  await request('compose.update', body);
  const saved = await request('compose.one?composeId=' + COMPOSE_ID);
  requireThat(saved.env === env, 'Environment did not persist');
  const drifted = PRESERVED_FIELDS.filter(field => digestOf(before[field]) !== digestOf(saved[field]));
  requireThat(!drifted.length, 'Dokploy update changed unrelated fields: ' + drifted.join(','));
  return saved;
}

// Success is only claimed for a container that actually runs the verified image config.
async function verifyContainer({ trpc, expectedConfig, expectedRevision, previousContainer, service }) {
  const containers = await trpc('docker.getContainersByAppNameMatch', { appName: APP_NAME, appType: 'docker-compose' });
  const running = (containers || []).find(c => c.name === service && c.state === 'running');
  requireThat(running, 'No running ' + service + ' container after deployment');
  requireThat(running.containerId !== previousContainer, 'Container was not recreated; the new image reference did not reach compose');
  const inspect = await trpc('docker.getConfig', { containerId: running.containerId });
  requireThat(inspect && typeof inspect === 'object', 'Container inspect unavailable');
  requireThat(inspect.State?.Running === true, 'Container is not running');
  requireThat(typeof inspect.Image === 'string' && inspect.Image.startsWith('sha256:'), 'Container image identity unavailable');
  if (expectedConfig) {
    requireThat(inspect.Image === expectedConfig, 'Running container image ' + inspect.Image + ' is not the verified image ' + expectedConfig);
  }
  if (expectedRevision) {
    requireThat(inspect.Config?.Labels?.['org.opencontainers.image.revision'] === expectedRevision, 'Running container revision differs from the verified source');
  }
  return { containerId: running.containerId, image: inspect.Image, restartCount: inspect.RestartCount };
}

export async function release({ env, receipt, request, rollback = false, now = Date.now, sleep = ms => new Promise(r => setTimeout(r, ms)), timeoutMs = 420000 }) {
  if (env.GITHUB_REF !== 'refs/heads/main') return { skipped: 'non-main ref' };
  if (!rollback) {
    requireThat(/^[0-9a-f]{40}$/.test(env.SOURCE_COMMIT || ''), 'Missing pushed SHA');
    requireThat(receipt?.source_sha === env.SOURCE_COMMIT, 'Receipt source differs from the pushed SHA');
    requireThat(isImmutableImage(receipt.image), 'Receipt must carry an immutable AutoPCR image');
    requireThat(/^sha256:[0-9a-f]{64}$/.test(receipt.image_config || ''), 'Receipt must carry the image config digest');
  }
  // Dokploy reads are tRPC GETs; the compose writes below stay on the REST surface.
  const trpc = async (name, payload) => {
    const response = await request(`trpc/${name}?input=${encodeURIComponent(JSON.stringify({ json: payload }))}`);
    return response?.result?.data?.json;
  };

  const before = await request('compose.one?composeId=' + COMPOSE_ID);
  if (env.DOKPLOY_EXPECTED_GIT_URL) requireThat(before.customGitUrl === env.DOKPLOY_EXPECTED_GIT_URL, 'Dokploy repository differs from expected source');
  requireThat(before.composeId === COMPOSE_ID && before.appName === APP_NAME, 'Unexpected Dokploy compose');
  requireThat(before.sourceType === 'git' && before.customGitBranch === 'main' && before.composePath === './docker-compose.yaml', 'Dokploy git source changed');
  requireThat(before.composeStatus !== 'running', 'Another Dokploy deployment is running');

  // AUTOPCR_CONFIRMED_IMAGE is the last image proven to run; AUTOPCR_PREVIOUS_IMAGE is what
  // rollback returns to. Neither moves until a deployment is verified, so a failed or
  // repeated attempt cannot consume the recovery point.
  const confirmed = envValue(before.env, 'AUTOPCR_CONFIRMED_IMAGE') || FALLBACK_IMAGE;
  const confirmedConfig = envValue(before.env, 'AUTOPCR_CONFIRMED_CONFIG') || FALLBACK_CONFIG;
  const rollbackConfig = envValue(before.env, 'AUTOPCR_PREVIOUS_CONFIG');
  const rollbackPoint = envValue(before.env, 'AUTOPCR_PREVIOUS_IMAGE');
  const declared = envValue(before.env, 'AUTOPCR_IMAGE') || FALLBACK_IMAGE;
  requireThat(isImmutableImage(confirmed), 'Confirmed image is not an immutable reference');
  requireThat(isImmutableImage(declared), 'Declared image is not an immutable reference');
  const target = rollback ? rollbackPoint : receipt.image;
  requireThat(isImmutableImage(target), rollback ? 'No recovery point recorded; refusing to guess' : 'Target image is not immutable');
  // The config travels with the reference, recorded when that image was verified; a rollback
  // without one is refused before any write instead of being checked against a guess.
  const targetConfig = rollback ? envValue(before.env, 'AUTOPCR_PREVIOUS_CONFIG') : receipt.image_config;
  requireThat(/^sha256:[0-9a-f]{64}$/.test(targetConfig || ''), rollback
    ? 'No verified image config recorded for the recovery point; refusing to guess'
    : 'No verified image config for the target image');

  const containersBefore = await trpc('docker.getContainersByAppNameMatch', { appName: APP_NAME, appType: 'docker-compose' });
  const previousContainer = (containersBefore || []).find(c => c.name === SERVICE && c.state === 'running')?.containerId;
  // Observed, not assumed: the config of the image actually running before this attempt.
  const previousInspect = previousContainer ? await trpc('docker.getConfig', { containerId: previousContainer }) : null;
  const previousConfig = /^sha256:[0-9a-f]{64}$/.test(previousInspect?.Image || '') ? previousInspect.Image : undefined;

  // Step 1: point compose at the target only. The recovery point stays where it was.
  let state = await persistEnv({ request, before, env: setEnv(before.env, { AUTOPCR_IMAGE: target }) });

  // Dokploy overwrites title and description from git state, so the only identifier this run
  // can claim is the deployment record that did not exist before the request. Exactly one may
  // appear; two means another writer queued work and this run must not guess.
  const knownIds = new Set(((await trpc('deployment.allByCompose', { composeId: COMPOSE_ID })) || []).map(d => d.deploymentId));
  const startedAt = now();
  const accepted = await request('compose.deploy', {
    composeId: COMPOSE_ID,
    title: rollback ? 'AutoPCR rollback to ' + target.slice(-12) : 'AutoPCR deploy ' + String(receipt.source_sha || '').slice(0, 12),
    description: 'image=' + target,
  });
  const acceptedId = accepted?.deploymentId || accepted?.id;

  const deadline = startedAt + timeoutMs;
  let deployment;
  while (now() < deadline) {
    await sleep(10000);
    const items = await trpc('deployment.allByCompose', { composeId: COMPOSE_ID });
    requireThat(Array.isArray(items), 'Deployment query unavailable');
    if (acceptedId) {
      // When Dokploy hands back an id, that record is the only acceptable outcome; another
      // new record must never be substituted for it.
      deployment = items.find(d => d.deploymentId === acceptedId);
    } else {
      const fresh = items.filter(d => !knownIds.has(d.deploymentId));
      requireThat(fresh.length <= 1, 'More than one deployment started during this run; refusing to guess which one is ours');
      deployment = fresh[0];
    }
    if (deployment?.status === 'error') {
      throw new Error('Dokploy deployment failed: ' + deployment.deploymentId + (await failureDetail(trpc, deployment)));
    }
    if (deployment?.status === 'done') break;
  }
  if (!deployment) {
    throw new Error(acceptedId
      ? 'Deployment ' + acceptedId + ' never appeared; refusing to accept another record'
      : 'No deployment from this run was created within ' + timeoutMs + 'ms');
  }
  requireThat(deployment.status === 'done', 'Deployment ' + deployment.deploymentId + ' did not finish within ' + timeoutMs + 'ms');

  // Step 2: only a container running the verified image config counts as success. This holds
  // for rollback too: "different from before" would accept a container that failed to move.
  const container = await verifyContainer({
    trpc,
    expectedConfig: targetConfig,
    expectedRevision: rollback ? undefined : receipt.source_sha,
    previousContainer,
    service: SERVICE,
  });

  // Step 3: promote the verified image and move the recovery point in one verified write.
  const nextPrevious = rollback ? declared : (target === confirmed ? rollbackPoint : confirmed);
  const nextPreviousConfig = rollback
    ? (previousConfig || undefined)
    : (target === confirmed ? rollbackConfig : confirmedConfig);
  state = await persistEnv({
    request,
    before: state,
    env: setEnv(state.env, {
      AUTOPCR_IMAGE: target,
      AUTOPCR_CONFIRMED_IMAGE: target,
      AUTOPCR_CONFIRMED_CONFIG: targetConfig,
      AUTOPCR_PREVIOUS_IMAGE: nextPrevious,
      AUTOPCR_PREVIOUS_CONFIG: nextPreviousConfig,
    }),
  });

  return {
    compose_id: COMPOSE_ID,
    image: target,
    previous_image: nextPrevious || null,
    confirmed_image: target,
    image_config: targetConfig,
    source_sha: rollback ? null : receipt.source_sha,
    deployment_id: deployment.deploymentId,
    deployment_status: deployment.status,
    container_id: container.containerId,
    container_image: container.image,
    restart_count: container.restartCount,
  };
}

export function transportCodes(error) {
  const allowed = new Set(['ENOTFOUND', 'EAI_AGAIN', 'ECONNREFUSED', 'ECONNRESET', 'ENETUNREACH', 'EHOSTUNREACH', 'ETIMEDOUT', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_SOCKET', 'CERT_HAS_EXPIRED', 'DEPTH_ZERO_SELF_SIGNED_CERT', 'UNABLE_TO_VERIFY_LEAF_SIGNATURE', 'ERR_TLS_CERT_ALTNAME_INVALID']);
  const found = new Set();
  const walk = (value, depth = 0) => {
    if (!value || depth > 5) return;
    if (allowed.has(value.code)) found.add(value.code);
    if (value.name === 'TimeoutError' || value.name === 'AbortError') found.add(value.name);
    walk(value.cause, depth + 1);
    if (Array.isArray(value.errors)) value.errors.forEach(e => walk(e, depth + 1));
  };
  walk(error);
  return [...found].join(',') || 'unclassified';
}

export async function connectionEvidence(base) {
  let addresses = [];
  try { addresses = (await lookup(base.hostname, { all: true })).filter(v => isIP(v.address)).map(v => v.address); } catch {}
  let extraHosts = null;
  try {
    const id = fs.readFileSync('/etc/hostname', 'utf8').trim();
    if (/^[a-f0-9]{12,64}$/.test(id)) {
      const result = JSON.parse(execFileSync('docker', ['inspect', '--format', '{{json .HostConfig.ExtraHosts}}', id], { timeout: 3000, stdio: ['ignore', 'pipe', 'ignore'] }));
      extraHosts = (result || []).filter(v => v.startsWith(base.hostname + ':') || v.startsWith(base.hostname + '=')).map(v => v.slice(base.hostname.length + 1)).filter(v => isIP(v));
    }
  } catch {}
  return { hostname: base.hostname, port: base.port || '443', addresses, extra_hosts: extraHosts };
}

export async function dokployFetch(url, options, address = process.env.DOKPLOY_CONNECT_ADDRESS) {
  if (!address) return fetch(url, options);
  const target = new URL(url);
  requireThat(target.hostname === 'dokploy.ops.lumokato.com' && isIP(address) === 4, 'Invalid Dokploy connection override');
  // Connect by IP while preserving URL hostname for Host, SNI and TLS validation.
  return new Promise((resolve, reject) => {
    const req = httpsRequest(target, { method: options.method, headers: options.headers,
      signal: options.signal, servername: target.hostname, agent: false,
      lookup: (_host, opts, callback) => opts?.all
        ? callback(null, [{ address, family: 4 }]) : callback(null, address, 4),
    }, res => {
      const chunks = [];
      let size = 0;
      res.on('data', chunk => {
        size += chunk.length;
        if (size > 8 * 1024 * 1024) res.destroy(new Error('Dokploy response exceeds limit'));
        else chunks.push(chunk);
      });
      res.on('error', reject);
      res.on('end', () => resolve(new Response([204, 205, 304].includes(res.statusCode) ? null : Buffer.concat(chunks), { status: res.statusCode, headers: res.headers })));
    });
    req.on('error', reject);
    req.end(options.body);
  });
}

async function main() {
  const mode = process.argv[2];
  if (mode === 'record') {
    const [manifestFile, outputFile, source, imageId, assetHash, repository] = process.argv.slice(3);
    const receipt = recordManifest(JSON.parse(fs.readFileSync(manifestFile, 'utf8')), source, imageId, assetHash, repository);
    fs.writeFileSync(outputFile, JSON.stringify(receipt) + '\n', { mode: 0o600 });
    console.log(JSON.stringify(receipt));
    return;
  }
  requireThat(mode === 'deploy' || mode === 'rollback' || mode === 'preflight', 'Expected record, preflight, deploy or rollback');
  if (mode !== 'preflight' && process.env.GITHUB_REF !== 'refs/heads/main') { console.log('Skip production deployment: non-main ref'); return; }
  const base = new URL(process.env.DOKPLOY_API_URL);
  requireThat(base.protocol === 'https:' && !base.username && !base.password && !base.search && !base.hash, 'Invalid Dokploy API URL');
  requireThat(process.env.DOKPLOY_API_KEY, 'Missing Dokploy API key');
  console.log('Dokploy connection ' + JSON.stringify(await connectionEvidence(base)));
  const request = async (path, payload) => {
    let response;
    try {
      response = await dokployFetch(base.href.replace(/\/$/, '') + '/' + path, {
        method: payload === undefined ? 'GET' : 'POST',
        headers: { 'x-api-key': process.env.DOKPLOY_API_KEY, 'Content-Type': 'application/json' },
        body: payload === undefined ? undefined : JSON.stringify(payload),
        signal: AbortSignal.timeout(30000),
        redirect: 'error',
      });
    } catch (error) {
      throw new Error(path.split('?')[0] + ' transport failed codes=' + transportCodes(error) + '; read deployment state before retrying');
    }
    requireThat(response.ok, path.split('?')[0] + ' HTTP ' + response.status + '; read deployment state before retrying');
    return response.status === 204 ? null : response.json();
  };
  const rollback = mode === 'rollback';
  if (mode === 'preflight') {
    const state = await request('compose.one?composeId=' + COMPOSE_ID);
    if (process.env.DOKPLOY_EXPECTED_GIT_URL) requireThat(state.customGitUrl === process.env.DOKPLOY_EXPECTED_GIT_URL, 'Dokploy repository differs from expected source');
    requireThat(state.composeId === COMPOSE_ID && state.appName === APP_NAME && state.sourceType === 'git' && state.composePath === './docker-compose.yaml', 'Unexpected Dokploy compose');
    const containers = await request(`trpc/docker.getContainersByAppNameMatch?input=${encodeURIComponent(JSON.stringify({ json: { appName: APP_NAME, appType: 'docker-compose' } }))}`);
    requireThat(containers?.result?.data?.json, 'Container query returned no data');
    const running = containers.result.data.json.filter(c => c.state === 'running');
    const inspect = running.length
      ? await request(`trpc/docker.getConfig?input=${encodeURIComponent(JSON.stringify({ json: { containerId: running[0].containerId } }))}`)
      : null;
    console.log(JSON.stringify({
      compose_id: COMPOSE_ID, status: state.composeStatus,
      image: envValue(state.env, 'AUTOPCR_IMAGE') || null,
      confirmed_image: envValue(state.env, 'AUTOPCR_CONFIRMED_IMAGE') || null,
      confirmed_config: envValue(state.env, 'AUTOPCR_CONFIRMED_CONFIG') || null,
      previous_image: envValue(state.env, 'AUTOPCR_PREVIOUS_IMAGE') || null,
      previous_config: envValue(state.env, 'AUTOPCR_PREVIOUS_CONFIG') || null,
      containers: running.map(c => ({ containerId: c.containerId, state: c.state, status: c.status })),
      running_image: inspect?.result?.data?.json?.Image || null,
    }));
    return;
  }
  const receipt = rollback ? {} : JSON.parse(fs.readFileSync(process.env.CI_IMAGE_RECEIPT, 'utf8'));
  console.log(JSON.stringify(await release({ env: process.env, receipt, request, rollback })));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
