// Opt-in protocol integration: real pinned regctl, isolated local registry fixture.
// No production writes, Docker daemon, ARM execution, or remote credentials.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn, spawnSync } from 'node:child_process';
import { gunzipSync } from 'node:zlib';
const binary = process.env.AUTOPCR_TEST_REGCTL;
const sha = b => 'sha256:' + crypto.createHash('sha256').update(b).digest('hex');
test('real regctl imports Docker archive through a 1MiB-limited HTTP registry', { skip: !binary }, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-wire-'));
  let server;
  try {
    // This is a labelled test fixture, not a substitute application image.
    const layer = crypto.randomBytes(3 * 1024 * 1024 + 57);
    fs.writeFileSync(path.join(directory, 'layer.tar'), layer);
    const config = Buffer.from(JSON.stringify({ architecture: 'arm64', os: 'linux', rootfs: { type: 'layers', diff_ids: [sha(layer)] } }));
    fs.writeFileSync(path.join(directory, 'config.json'), config);
    fs.writeFileSync(path.join(directory, 'manifest.json'), JSON.stringify([{ Config: 'config.json', RepoTags: ['test:latest'], Layers: ['layer.tar'] }]));
    assert.equal(spawnSync('tar', ['-cf', path.join(directory, 'image.tar'), '-C', directory, 'manifest.json', 'config.json', 'layer.tar']).status, 0);
    const blobs = new Map(), sessions = new Map(), manifests = new Map(), patches = [];
    let oversized = 0;
    server = http.createServer(async (req, res) => {
      const url = new URL(req.url, 'http://localhost');
      const chunks = []; for await (const c of req) chunks.push(c);
      const bytes = Buffer.concat(chunks);
      const send = (code, headers = {}, body = '') => { res.writeHead(code, { 'Docker-Distribution-Api-Version': 'registry/2.0', ...headers }); res.end(body); };
      const base = '/v2/multica/autopcr/';
      if (req.headers.authorization !== 'Basic ' + Buffer.from('probe:fixture').toString('base64')) {
        return send(401, { 'WWW-Authenticate': 'Basic realm="fixture"' });
      }
      if (url.pathname === '/v2/') return send(200, { 'Content-Type': 'application/json' }, '{}');
      if (url.pathname.startsWith(base + 'blobs/sha256:')) {
        const key = url.pathname.split('/').at(-1);
        if (!blobs.has(key)) return send(404);
        return send(200, { 'Content-Length': blobs.get(key).length, 'Docker-Content-Digest': key }, req.method === 'HEAD' ? '' : blobs.get(key));
      }
      if (url.pathname.startsWith(base + 'manifests/')) {
        const key = url.pathname.split('/').at(-1);
        if (req.method === 'PUT') { manifests.set(key, bytes); return send(201, { 'Docker-Content-Digest': sha(bytes) }); }
        const manifest = manifests.get(key);
        if (!manifest) return send(404);
        return send(200, { 'Content-Type': 'application/vnd.docker.distribution.manifest.v2+json', 'Content-Length': manifest.length, 'Docker-Content-Digest': sha(manifest) }, req.method === 'HEAD' ? '' : manifest);
      }
      if (req.method === 'POST') {
        const id = String(sessions.size + 1); sessions.set(id, Buffer.alloc(0));
        return send(202, { Location: base + 'blobs/uploads/' + id, Range: '0-0', 'Docker-Upload-UUID': id });
      }
      const id = url.pathname.split('/').at(-1);
      let data = sessions.get(id);
      if (!data) return send(404);
      if (bytes.length > 1048576) { oversized++; return send(499); }
      if (req.method === 'PATCH') {
        patches.push(bytes.length);
        data = Buffer.concat([data, bytes]); sessions.set(id, data);
        return send(202, { Location: base + 'blobs/uploads/' + id, Range: '0-' + (data.length - 1), 'Docker-Upload-UUID': id });
      }
      if (req.method === 'GET') return send(204, { Location: base + 'blobs/uploads/' + id, Range: '0-' + Math.max(0, data.length - 1) });
      if (req.method === 'PUT') {
        data = Buffer.concat([data, bytes]);
        if (sha(data) !== url.searchParams.get('digest')) return send(400);
        blobs.set(sha(data), data);
        return send(201, { Location: base + 'blobs/' + sha(data), 'Docker-Content-Digest': sha(data) });
      }
      return send(404);
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const host = '127.0.0.1:' + server.address().port;
    fs.writeFileSync(path.join(directory, 'config.json'), JSON.stringify({ auths: { [host]: { auth: Buffer.from('probe:fixture').toString('base64') } } }));
    const env = { ...process.env, REGCTL_CONFIG: path.join(directory, 'regctl.json'), DOCKER_CONFIG: directory };
    async function command(args) {
      const process = spawn(binary, args, { env });
      let stdout = '', stderr = '';
      process.stdout.on('data', b => { stdout += b; }); process.stderr.on('data', b => { stderr += b; });
      const code = await new Promise(resolve => process.on('close', resolve));
      assert.equal(code, 0, stderr);
      return stdout;
    }
    const registry = 'http://' + host + '/v2/multica/autopcr/blobs/uploads/';
    const headers = { Authorization: 'Basic ' + Buffer.from('probe:fixture').toString('base64') };
    const start = await fetch(registry, { method: 'POST', headers });
    assert.equal(start.status, 202);
    const largePut = await fetch(new URL(start.headers.get('location'), registry), { method: 'PUT', headers, body: layer });
    assert.equal(largePut.status, 499);
    await command(['registry', 'set', host, '--tls', 'disabled', '--blob-chunk', '1048576', '--blob-max', '1048576', '--skip-check']);
    const image = host + '/multica/autopcr:fixture';
    await command(['image', 'import', image, path.join(directory, 'image.tar')]);
    const raw = await command(['manifest', 'get', image, '--format', 'raw-body']);
    const published = JSON.parse(raw);
    assert.equal(published.config.digest, sha(config));
    assert.deepEqual(blobs.get(sha(config)), config);
    assert.deepEqual(gunzipSync(blobs.get(published.layers[0].digest)), layer);
    assert.equal(oversized, 1, 'only the deliberate monolithic PUT should be rejected');
    assert(patches.length >= 3 && Math.max(...patches) <= 1048576);
    const layerDigest = sha(Buffer.from(raw));
    manifests.set(layerDigest, Buffer.from(raw));
    await command(['image', 'copy', host + '/multica/autopcr@' + layerDigest, host + '/multica/autopcr:latest']);
    assert.deepEqual(manifests.get('latest'), manifests.get('fixture'));
    console.log(`wire: patches=${patches.length} max=${Math.max(...patches)} oversized=${oversized} config=${published.config.digest}`);
  } finally {
    if (server?.listening) await new Promise(resolve => server.close(resolve));
    fs.rmSync(directory, { recursive: true, force: true });
  }
});
