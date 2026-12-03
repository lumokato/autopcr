import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { transportCodes, connectionEvidence, dokployFetch } from './ci-deploy.mjs';

test('transport codes are allowlisted and aggregate nested failures without leaking values', () => {
  assert.equal(transportCodes({ message: 'secret', cause: { errors: [{ code: 'ECONNREFUSED' }, { code: 'ETIMEDOUT' }] } }), 'ECONNREFUSED,ETIMEDOUT');
  assert.equal(transportCodes({ code: 'secret', cause: { code: 'ERR_TLS_CERT_ALTNAME_INVALID' } }), 'ERR_TLS_CERT_ALTNAME_INVALID');
  assert.equal(transportCodes({ name: 'TimeoutError', message: 'secret' }), 'TimeoutError');
  assert.equal(transportCodes({ message: 'https://bot:secret@host' }), 'unclassified');
});
test('evidence includes only hostname, port, IPs and selected ExtraHosts', async () => {
  const evidence = await connectionEvidence(new URL('https://localhost:443/private?token=secret'));
  assert.deepEqual(Object.keys(evidence), ['hostname', 'port', 'addresses', 'extra_hosts']);
  assert(!JSON.stringify(evidence).includes('secret'));
  assert.equal(evidence.hostname, 'localhost');
});
test('feature branch preflight performs only GET and reports a safe fetch failure', () => {
  const code = `globalThis.fetch=async(u,o)=>{if(o.method!=='GET')throw Error('unsafe');throw Object.assign(Error('secret'),{cause:{code:'ECONNREFUSED'}})};process.argv=['node','scripts/ci-deploy.mjs','preflight'];await import('./scripts/ci-deploy.mjs');`;
  const result = spawnSync(process.execPath, ['--input-type=module', '-e', code], { env: { ...process.env, GITHUB_REF: 'refs/heads/feature', DOKPLOY_API_URL: 'https://localhost/api', DOKPLOY_API_KEY: 'secret' }, encoding: 'utf8' });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /compose.one transport failed codes=ECONNREFUSED/);
  assert(!result.stderr.includes('secret'));
});
test('dial override rejects unrelated hosts and invalid addresses before requesting', async () => {
  await assert.rejects(dokployFetch('https://other.invalid/api', {}, '127.0.0.1'), /Invalid Dokploy/);
  await assert.rejects(dokployFetch('https://dokploy.ops.lumokato.com/api', {}, 'other.invalid'), /Invalid Dokploy/);
});
test('feature branch deploy still skips before any request', () => {
  const result = spawnSync(process.execPath, ['scripts/ci-deploy.mjs', 'deploy'], { env: { ...process.env, GITHUB_REF: 'refs/heads/feature' }, encoding: 'utf8' });
  assert.equal(result.status, 0);
  assert.match(result.stdout, /Skip production deployment/);
});
