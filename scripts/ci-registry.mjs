#!/usr/bin/env node
// Use PCRDB's proven regctl import path: bounded uploads instead of docker push.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

export const REGCTL_SHA256 = '4da11cfe7009661a498ffafc11f510049864ffb4eb44961743618b3975db3c55';
export const REGCTL_URL = 'https://github.com/regclient/regclient/releases/download/v0.9.2/regctl-linux-amd64';
const assert = (ok, message) => { if (!ok) throw new Error(message); };
const sha = bytes => 'sha256:' + crypto.createHash('sha256').update(bytes).digest('hex');
// Emit an allowlisted diagnostic, never arbitrary stderr: regctl errors may
// contain Basic/Bearer credentials, signed upload URLs, or response bodies.
export function diagnostic(result) {
  const text = String(result.stderr || '');
  const statuses = [...new Set([...text.matchAll(/(?:HTTP(?:\/\d(?:\.\d)?)?\s+|status(?:\s+code)?[=:\s]+|response[=:\s]+)([45]\d\d)\b/gi)].map(m => m[1]))];
  const reasons = [
    ['timeout', /timed?\s*out|timeout|deadline exceeded/i],
    ['connection-reset', /connection reset|ECONNRESET/i],
    ['connection-refused', /connection refused|ECONNREFUSED/i],
    ['dns', /no such host|ENOTFOUND|name resolution/i],
    ['tls', /x509:|TLS handshake|certificate verify/i],
    ['unauthorized', /unauthorized|authentication required/i],
    ['denied', /denied|forbidden/i],
    ['unexpected-eof', /unexpected EOF/i],
    ['disk-full', /no space left on device|ENOSPC/i],
  ].filter(([, pattern]) => pattern.test(text)).map(([label]) => label);
  const code = ['ETIMEDOUT', 'ENOBUFS', 'ENOENT', 'EACCES'].includes(result.error?.code) ? result.error.code : 'none';
  const signal = ['SIGTERM', 'SIGKILL', 'SIGABRT'].includes(result.signal) ? result.signal : 'none';
  return `exit=${Number.isInteger(result.status) ? result.status : 'none'} signal=${signal} spawn_error=${code} http=${statuses.join(',') || 'unknown'} reason=${reasons.join(',') || 'unclassified'}`;
}

export function command(name, args, env) {
  const operation = ['registry', 'image', 'manifest'].includes(args[0])
    ? args.slice(0, 2).filter(x => /^[a-z-]+$/.test(x)).join(' ')
    : ['save', 'curl', 'bash'].includes(args[0]) ? args[0] : 'command';
  const label = path.basename(name) + ' ' + operation;
  const started = Date.now();
  console.error('publication start: ' + label);
  const result = spawnSync(name, args, { env, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
  const elapsed = Math.round((Date.now() - started) / 1000);
  if (result.status !== 0 || result.error || result.signal) {
    throw new Error(`${label} failed elapsed_seconds=${elapsed} ${diagnostic(result)}`);
  }
  console.error(`publication complete: ${label} elapsed_seconds=${elapsed}`);
  return result.stdout;
}

export async function run(mode, image, receiptFile, { env = process.env, exec = command } = {}) {
  const match = /^(docker\.at\.lineskys\.com:2678|ghcr\.io)\/(multica\/autopcr|lumokato\/autopcr):([0-9a-f]{12})$/.exec(image || '');
  assert(match, 'Invalid AutoPCR image reference');
  const [, host, repository, tag] = match;
  assert((host === 'ghcr.io' && repository === 'lumokato/autopcr') || (host === 'docker.at.lineskys.com:2678' && repository === 'multica/autopcr'), 'Unexpected AutoPCR repository');
  assert(/^[0-9a-f]{40}$/.test(env.SOURCE_COMMIT || '') && tag === env.SOURCE_COMMIT.slice(0, 12), 'Source/tag mismatch');
  assert(mode === 'publish' || mode === 'promote', 'Unknown registry command');
  assert(mode !== 'promote' || env.GITHUB_REF === 'refs/heads/main', 'Only main may advance latest');
  const directory = fs.mkdtempSync(path.join(process.cwd(), '.autopcr-publish-'));
  const childEnv = { ...env, REGCTL_CONFIG: path.join(directory, 'regctl.json') };
  try {
    assert(childEnv.DOCKER_CONFIG, 'Missing job Docker configuration');
    const binary = path.join(childEnv.DOCKER_CONFIG, 'autopcr-regctl');
    // Reuse the verified binary within this job only. Never trust installed bytes without the pin.
    if (!fs.existsSync(binary)) {
      const installed = exec('bash', ['-c', 'command -v regctl || true'], childEnv).trim();
      if (installed && sha(fs.readFileSync(installed)) === 'sha256:' + REGCTL_SHA256) fs.copyFileSync(installed, binary);
      else exec('curl', ['-fLsS', '--retry', '3', '--connect-timeout', '15', '--max-time', '120', REGCTL_URL, '-o', binary], childEnv);
    }
    assert(sha(fs.readFileSync(binary)) === 'sha256:' + REGCTL_SHA256, 'regctl checksum mismatch');
    fs.chmodSync(binary, 0o700);
    // REGCTL_CONFIG is temporary; Docker login is read from existing DOCKER_CONFIG.
    exec(binary, ['registry', 'set', host, '--blob-chunk', '1048576', '--blob-max', '1048576', '--skip-check'], childEnv);
    return publishWithRegctl(mode, image, receiptFile, { directory, childEnv, binary, exec });
  } finally { fs.rmSync(directory, { recursive: true, force: true }); }
}

// Moby 28 decodes OCI config into container.Config before serving inspect.
// Its non-omitempty fields materialize Go zero values absent from OCI JSON.
// Normalize only those documented fields; all other keys and nonzero values
// remain strict, including unknown future runtime settings.
const INSPECT_DEFAULTS = Object.freeze({
  Hostname: '', Domainname: '', User: '', AttachStdin: false,
  AttachStdout: false, AttachStderr: false, Tty: false, OpenStdin: false,
  StdinOnce: false, Env: null, Cmd: null, Image: '', Volumes: null,
  WorkingDir: '', Entrypoint: null, OnBuild: null, Labels: null,
});
export function runtimeConfigDifferences(archived, inspected) {
  assert(archived && inspected && typeof archived === 'object' && typeof inspected === 'object'
    && !Array.isArray(archived) && !Array.isArray(inspected), 'Invalid runtime configuration');
  const left = { ...INSPECT_DEFAULTS, ...archived };
  const right = { ...INSPECT_DEFAULTS, ...inspected };
  return [...new Set([...Object.keys(left), ...Object.keys(right)])]
    .filter(key => !isDeepStrictEqual(left[key], right[key])).sort();
}

export function archiveConfig(archive, image, source, env, exec = command) {
  const inspected = JSON.parse(exec('docker', ['image', 'inspect', image], env));
  assert(inspected.length === 1, 'Expected one inspected image');
  const local = inspected[0];
  const entries = JSON.parse(exec('tar', ['-xOf', archive, 'manifest.json'], env));
  assert(entries.length === 1 && entries[0].RepoTags?.includes(image), 'Saved archive image mismatch');
  const entry = entries[0];
  assert(typeof entry.Config === 'string' && /^(?:[a-f0-9]+\.json|blobs\/sha256\/[a-f0-9]{64})$/.test(entry.Config), 'Unsafe archive config path');
  const bytes = exec('tar', ['-xOf', archive, entry.Config], env);
  const config = JSON.parse(bytes);
  const digest = sha(Buffer.from(bytes));
  assert(entry.Config.replace(/^blobs\/sha256\//, '').replace(/\.json$/, '') === digest.slice(7), 'Archive config content digest mismatch');
  assert(config.architecture === 'arm64' && config.os === 'linux' && local.Architecture === 'arm64' && local.Os === 'linux', 'Archive platform mismatch');
  assert(config.config?.Labels?.['org.opencontainers.image.revision'] === source && local.Config?.Labels?.['org.opencontainers.image.revision'] === source, 'Archive revision mismatch');
  assert(JSON.stringify(config.rootfs?.diff_ids) === JSON.stringify(local.RootFS?.Layers) && Array.isArray(config.rootfs?.diff_ids) && config.rootfs.diff_ids.length === entry.Layers?.length, 'Archive layer identity mismatch');
  const differences = runtimeConfigDifferences(config.config, local.Config);
  const knownFields = new Set([...Object.keys(INSPECT_DEFAULTS), 'ExposedPorts', 'Healthcheck',
    'ArgsEscaped', 'NetworkDisabled', 'MacAddress', 'StopSignal', 'StopTimeout', 'Shell']);
  // Never include arbitrary keys or values: they could carry credentials.
  const safeFields = [...new Set(differences.map(key => knownFields.has(key) ? key : '(unknown)'))];
  assert(!differences.length, 'Archive runtime configuration mismatch: ' + safeFields.join(', '));
  return digest;
}

export function publishWithRegctl(mode, image, receiptFile, { directory, childEnv, binary, exec = command }) {
  const repository = image.slice(0, image.lastIndexOf(':'));
  const manifest = ref => {
    const raw = exec(binary, ['manifest', 'get', ref, '--format', 'raw-body'], childEnv);
    const value = JSON.parse(raw);
    assert(value.schemaVersion === 2 && value.config?.digest && Array.isArray(value.layers), 'Expected a single image manifest');
    return { value, digest: sha(Buffer.from(raw)) };
  };
  if (mode === 'publish') {
    const archive = path.join(directory, 'image.tar');
    exec('docker', ['save', image, '--output', archive], childEnv);
    const config = archiveConfig(archive, image, childEnv.SOURCE_COMMIT, childEnv, exec);
    exec(binary, ['image', 'import', image, archive], childEnv);
    const published = manifest(image);
    assert(published.value.config.digest === config, 'Published config differs from verified local image');
    fs.writeFileSync(path.join(childEnv.DOCKER_CONFIG, 'autopcr-verified-config'), config + '\n');
    return published.digest;
  }
  const receipt = JSON.parse(fs.readFileSync(receiptFile));
  assert(receipt.source_sha === childEnv.SOURCE_COMMIT && receipt.image?.startsWith(repository + '@sha256:'), 'Receipt source/repository mismatch');
  const expected = receipt.image.split('@')[1];
  assert(/^sha256:[0-9a-f]{64}$/.test(expected || ''), 'Invalid receipt digest');
  const candidate = manifest(receipt.image);
  assert(candidate.digest === expected && candidate.value.config.digest === receipt.image_config, 'Candidate differs from verified receipt');
  // Copy by immutable digest within the same repository: no layer re-upload.
  const latest = repository + ':latest';
  exec(binary, ['image', 'copy', receipt.image, latest], childEnv);
  assert(manifest(latest).digest === expected, 'latest digest differs from receipt');
  return expected;
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  run(...process.argv.slice(2)).then(digest => console.log('registry_digest=' + digest)).catch(error => {
    console.error('Registry publication failed: ' + error.message);
    process.exitCode = 1;
  });
}
