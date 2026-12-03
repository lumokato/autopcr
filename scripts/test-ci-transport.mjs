import test from 'node:test';
import assert from 'node:assert/strict';
import { execFile, spawnSync } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import https from 'node:https';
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
test('pinned HTTPS keeps hostname/SNI, validates TLS, sends auth/body, and never follows redirects', async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-tls-test-'));
  let server;
  try {
    const key = path.join(directory, 'key.pem'), cert = path.join(directory, 'cert.pem');
    const result = spawnSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-keyout', key, '-out', cert, '-subj', '/CN=dokploy.ops.lumokato.com'], { encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    const calls = [];
    server = https.createServer({ key: fs.readFileSync(key), cert: fs.readFileSync(cert) }, async (req, res) => {
      const chunks = []; for await (const chunk of req) chunks.push(chunk);
      calls.push({ host: req.headers.host, sni: req.socket.servername, method: req.method, auth: req.headers['x-api-key'], body: Buffer.concat(chunks).toString(), path: req.url });
      if (req.url === '/redirect') { res.writeHead(302, { location: 'https://other.invalid/steal' }); res.end(); }
      else if (req.url === '/empty') { res.writeHead(204); res.end(); }
      else if (req.url === '/hang') { /* client signal must abort */ }
      else { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end('{"ok":true}'); }
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;
    const program = `import {dokployFetch} from './scripts/ci-deploy.mjs';
      const base='https://dokploy.ops.lumokato.com:${port}';
      const response=await dokployFetch(base+'/api',{method:'POST',headers:{'x-api-key':'fixture-key'},body:'{"x":1}',signal:AbortSignal.timeout(3000)},'127.0.0.1');
      if((await response.json()).ok!==true)throw Error('body');
      const redirect=await dokployFetch(base+'/redirect',{method:'GET'},'127.0.0.1');if(redirect.status!==302)throw Error('redirect');
      const empty=await dokployFetch(base+'/empty',{method:'GET'},'127.0.0.1');if(empty.status!==204)throw Error('empty');
      try {await dokployFetch(base+'/hang',{method:'GET',signal:AbortSignal.timeout(100)},'127.0.0.1');throw Error('not aborted')}catch(e){if(e.message==='not aborted')throw e}
      console.log('verified');`;
    const run = promisify(execFile);
    const trusted = await run(process.execPath, ['--input-type=module', '-e', program], { env: { ...process.env, NODE_EXTRA_CA_CERTS: cert }, timeout: 10000 });
    assert.match(trusted.stdout, /verified/);
    assert.deepEqual(calls[0], { host: `dokploy.ops.lumokato.com:${port}`, sni: 'dokploy.ops.lumokato.com', method: 'POST', auth: 'fixture-key', body: '{"x":1}', path: '/api' });
    assert(!calls.some(c => c.path === '/steal'));
    await assert.rejects(run(process.execPath, ['--input-type=module', '-e', program], { env: { ...process.env, NODE_EXTRA_CA_CERTS: '' }, timeout: 5000 }), /self-signed|certificate/i);
  } finally {
    if (server) { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
    fs.rmSync(directory, { recursive: true, force: true });
  }
});
