#!/usr/bin/env node
// Use PCRDB's proven regctl import path: bounded uploads instead of docker push.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

export const REGCTL_SHA256 = '4da11cfe7009661a498ffafc11f510049864ffb4eb44961743618b3975db3c55';
export const REGCTL_URL = 'https://github.com/regclient/regclient/releases/download/v0.9.2/regctl-linux-amd64';
const assert = (ok, message) => { if (!ok) throw new Error(message); };
const sha = bytes => 'sha256:' + crypto.createHash('sha256').update(bytes).digest('hex');
function command(name, args, env) {
  const result = spawnSync(name, args, { env, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
  // Error output may contain registry credentials/URLs. Emit only fixed commands.
  assert(result.status === 0, path.basename(name) + ' failed');
  return result.stdout;
}

export async function run(mode, image, receiptFile, { env = process.env, exec = command } = {}) {
  const match = /^([^/]+)\/(multica\/autopcr):([0-9a-f]{12})$/.exec(image || '');
  assert(match, 'Invalid AutoPCR image reference');
  const [, host, , tag] = match;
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

export function publishWithRegctl(mode, image, receiptFile, { directory, childEnv, binary, exec = command }) {
  const repository = image.slice(0, image.lastIndexOf(':'));
  const manifest = ref => {
    const raw = exec(binary, ['manifest', 'get', ref, '--format', 'raw-body'], childEnv);
    const value = JSON.parse(raw);
    assert(value.schemaVersion === 2 && value.config?.digest && Array.isArray(value.layers), 'Expected a single image manifest');
    return { value, digest: sha(Buffer.from(raw)) };
  };
  if (mode === 'publish') {
    const config = exec('docker', ['image', 'inspect', '--format', '{{.Id}}', image], childEnv).trim();
    assert(/^sha256:[0-9a-f]{64}$/.test(config), 'Invalid inspected image config');
    const archive = path.join(directory, 'image.tar');
    exec('docker', ['save', image, '--output', archive], childEnv);
    exec(binary, ['image', 'import', image, archive], childEnv);
    const published = manifest(image);
    assert(published.value.config.digest === config, 'Published config differs from verified local image');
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
