import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { run, publishWithRegctl, REGCTL_SHA256, REGCTL_URL, diagnostic, command, archiveConfig, runtimeConfigDifferences } from './ci-registry.mjs';

const source = 'a'.repeat(40);
const image = 'docker.at.lineskys.com:2678/multica/autopcr:' + source.slice(0, 12);
const configuration = { Labels: { 'org.opencontainers.image.revision': source }, Cmd: ['python3', 'server.py'] };
const configBytes = JSON.stringify({ architecture: 'arm64', os: 'linux', config: configuration, rootfs: { diff_ids: [] } });
const config = 'sha256:' + crypto.createHash('sha256').update(configBytes).digest('hex');
const inspected = JSON.stringify([{ Id: 'sha256:' + 'f'.repeat(64), Architecture: 'arm64', Os: 'linux', Config: configuration, RootFS: { Layers: [] } }]);
const manifest = JSON.stringify({ schemaVersion: 2, config: { digest: config }, layers: [] });
const digest = 'sha256:' + crypto.createHash('sha256').update(manifest).digest('hex');
const immutable = image.split(':').slice(0, -1).join(':') + '@' + digest;
function fixture(options, check) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-registry-test-'));
  const calls = [];
  const receipt = path.join(directory, 'receipt.json');
  fs.writeFileSync(receipt, JSON.stringify({ source_sha: source, image: immutable, image_config: config, ...options.receipt }));
  const context = { directory, binary: '/verified/regctl', childEnv: { SOURCE_COMMIT: source, DOCKER_CONFIG: directory }, exec: (binary, args) => {
    calls.push([binary, ...args]);
    if (args[0] === 'image' && args[1] === 'inspect') return inspected;
    if (binary === 'tar') return args.at(-1) === 'manifest.json' ? JSON.stringify([{ Config: config.slice(7) + '.json', RepoTags: [image], Layers: [] }]) : configBytes;
    if (args[0] === 'manifest') return options.badConfig ? manifest.replace(config, 'sha256:' + 'c'.repeat(64)) : manifest;
    if (options.failImport && args[1] === 'import') throw new Error('import failed');
    if (options.failCopy && args[1] === 'copy') throw new Error('copy failed');
    return '';
  } };
  try { check({ directory, calls, receipt, context }); }
  finally { fs.rmSync(directory, { recursive: true, force: true }); }
}
test('publish saves inspected local image, imports once and rereads config identity', () => {
  fixture({}, ({ calls, receipt, context }) => {
    assert.equal(publishWithRegctl('publish', image, receipt, context), digest);
    assert.deepEqual(calls.map(c => c.slice(1, 3)), [['save', image], ['image', 'inspect'], ['-xOf', path.join(context.directory, 'image.tar')], ['-xOf', path.join(context.directory, 'image.tar')], ['image', 'import'], ['manifest', 'get']]);
    assert(!calls.some(c => c.includes('push') || c.includes('latest')));
  });
});
test('failed import or registry config mismatch stops publication', () => {
  for (const options of [{ failImport: true }, { badConfig: true }]) fixture(options, ({ receipt, context }) => {
    assert.throws(() => publishWithRegctl('publish', image, receipt, context));
  });
});
test('latest copies the receipt digest and reads it back, without reuploading layers', () => {
  fixture({}, ({ calls, receipt, context }) => {
    assert.equal(publishWithRegctl('promote', image, receipt, context), digest);
    assert.deepEqual(calls[1], ['/verified/regctl', 'image', 'copy', immutable, image.slice(0, image.lastIndexOf(':')) + ':latest']);
    assert.equal(calls.filter(c => c[1] === 'manifest').length, 2);
  });
});
test('wrong source/repository/digest/config and failed copy prevent successful promotion', () => {
  for (const options of [{ receipt: { source_sha: 'c'.repeat(40) } }, { receipt: { image: 'other/repo@' + digest } }, { receipt: { image: immutable.replace(digest, 'sha256:' + 'd'.repeat(64)) } }, { badConfig: true }, { failCopy: true }]) {
    fixture(options, ({ calls, receipt, context }) => {
      assert.throws(() => publishWithRegctl('promote', image, receipt, context));
      if (!options.failCopy) assert(!calls.some(c => c.includes('copy')));
    });
  }
});
test('non-main and malformed source are rejected before downloading tools', async () => {
  const exec = () => { throw new Error('unexpected command'); };
  await assert.rejects(run('promote', image, '', { env: { SOURCE_COMMIT: source, GITHUB_REF: 'refs/heads/feature' }, exec }), /Only main/);
  await assert.rejects(run('publish', image, '', { env: { SOURCE_COMMIT: 'bad' }, exec }), /Source/);
});
test('tool pin matches PCRDB v0.9.2; wrong downloaded bytes are refused', async () => {
  assert.equal(REGCTL_SHA256, '4da11cfe7009661a498ffafc11f510049864ffb4eb44961743618b3975db3c55');
  assert(REGCTL_URL.endsWith('/v0.9.2/regctl-linux-amd64'));
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-pin-test-'));
  try {
    await assert.rejects(run('publish', image, '', { env: { SOURCE_COMMIT: source, DOCKER_CONFIG: directory }, exec: (binary, args) => {
      if (binary === 'bash') return '';
      if (binary === 'curl') { fs.writeFileSync(args.at(-1), 'wrong binary'); return ''; }
      throw new Error('must not execute unverified bytes');
    } }), /checksum/);
  } finally { fs.rmSync(directory, { recursive: true, force: true }); }
});
test('workflow selects the cached regctl job image and verifies its pin before checkout/build', () => {
  const workflow = fs.readFileSync(new URL('../.forgejo/workflows/build.yml', import.meta.url), 'utf8');
  assert.match(workflow, /container:\n      image: multica-ci:inf339-regctl/);
  const preflight = workflow.split('      - name: Verify preinstalled publication tool before building\n        run: |\n')[1].split('      - name: Checkout pushed commit')[0];
  assert(preflight.includes(REGCTL_SHA256));
  assert(!preflight.includes('curl'));
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-preflight-'));
  try {
    // Execute the exact workflow shell with deterministic sha256sum/function probes.
    for (const scenario of ['good', 'wrong-pin', 'missing']) {
      const wrapper = `regctl() { :; }
sha256sum() { read -r pin filename; test \"$pin\" = ${REGCTL_SHA256}; test \"$filename\" = regctl; test ${scenario} = good; }
`;
      const script = scenario === 'missing' ? 'unset -f regctl 2>/dev/null || true\n' + preflight : wrapper + preflight;
      const result = spawnSync('/bin/bash', ['-c', script], { encoding: 'utf8', env: { PATH: directory } });
      assert.equal(result.status === 0, scenario === 'good', result.stderr);
    }
  } finally { fs.rmSync(directory, { recursive: true, force: true }); }
});
test('diagnostics distinguish HTTP 4xx/5xx, timeouts and process failures without exposing stderr', () => {
  for (const [stderr, expected] of [
    ['unexpected http status code: 499; Authorization: Bearer ***', 'http=499'],
    ['HTTP/2 503 url=https://user:***@registry/x?_state=private', 'http=503'],
    ['response=401 unauthorized Basic fixture-secret', 'http=401'],
    ['context deadline exceeded token=fixture-secret', 'reason=timeout'],
    ['dial tcp: i/o timeout', 'reason=timeout'],
    ['x509: certificate verify failed', 'reason=tls'],
    ['connection reset by peer', 'reason=connection-reset'],
    ['arbitrary private response fixture-secret', 'reason=unclassified'],
  ]) {
    const output = diagnostic({ status: 1, stderr });
    assert(output.includes(expected), output);
    assert(!output.includes('fixture-secret') && !output.includes('private') && !output.includes('https://'));
  }
  assert(diagnostic({ status: null, signal: 'SIGTERM', error: { code: 'ETIMEDOUT' } }).includes('spawn_error=ETIMEDOUT'));
  assert(diagnostic({ status: null, error: { code: 'ENOBUFS' } }).includes('spawn_error=ENOBUFS'));
});
test('real failed child retains safe status and exit classification while dropping stderr secrets', () => {
  assert.throws(() => command(process.execPath, ['-e', 'process.stderr.write("HTTP 502 Bearer fixture-secret https://user:pass@host/x?token=hidden"); process.exit(7)'], process.env), error => {
    assert.match(error.message, /exit=7/);
    assert.match(error.message, /http=502/);
    assert(!error.message.includes('fixture-secret') && !error.message.includes('hidden') && !error.message.includes('user:pass'));
    return true;
  });
  assert.equal(command(process.execPath, ['-e', 'process.stdout.write("manifest")'], process.env), 'manifest');
});
test('archive config digest is independent of containerd image ID and rejects wrong archive content', () => {
  for (const fault of ['', 'revision', 'platform', 'layers', 'runtime', 'digest', 'tag']) {
    const metadata = JSON.parse(configBytes);
    if (fault === 'revision') metadata.config.Labels['org.opencontainers.image.revision'] = '0'.repeat(40);
    if (fault === 'platform') metadata.architecture = 'amd64';
    if (fault === 'layers') metadata.rootfs.diff_ids = ['sha256:' + '0'.repeat(64)];
    if (fault === 'runtime') metadata.config.Cmd = ['wrong'];
    const bytes = JSON.stringify(metadata);
    const hash = crypto.createHash('sha256').update(bytes).digest('hex');
    const fake = (name, args) => {
      if (name === 'docker') return inspected;
      if (args.at(-1) === 'manifest.json') return JSON.stringify([{ Config: 'blobs/sha256/' + (fault === 'digest' ? '0'.repeat(64) : hash), RepoTags: [fault === 'tag' ? 'other' : image], Layers: [] }]);
      return bytes;
    };
    if (fault) assert.throws(() => archiveConfig('fixture.tar', image, source, {}, fake), undefined, fault);
    else assert.equal(archiveConfig('fixture.tar', image, source, {}, fake), config);
  }
});
const moby28 = JSON.parse(fs.readFileSync(new URL('./fixtures/moby28-runtime-config.json', import.meta.url)));
test('Moby 28 OCI to inspect roundtrip materializes defaults without changing runtime meaning', () => {
  assert.notDeepEqual(moby28.archive, moby28.inspect);
  assert.deepEqual(runtimeConfigDifferences(moby28.archive, moby28.inspect), []);
  const bytes = JSON.stringify({ architecture: 'arm64', os: 'linux', config: moby28.archive, rootfs: { diff_ids: [] } });
  const hash = crypto.createHash('sha256').update(bytes).digest('hex');
  const fake = (binary, args) => binary === 'docker'
    ? JSON.stringify([{ Architecture: 'arm64', Os: 'linux', Config: moby28.inspect, RootFS: { Layers: [] } }])
    : args.at(-1) === 'manifest.json'
      ? JSON.stringify([{ Config: hash + '.json', RepoTags: [image], Layers: [] }]) : bytes;
  assert.equal(archiveConfig('fixture.tar', image, source, {}, fake), 'sha256:' + hash);
});
test('runtime defaults do not hide actual user, command, environment or security changes', () => {
  const mutations = { User: '1000', Cmd: ['wrong'], Entrypoint: ['/wrong'], Env: ['TOKEN=private'],
    WorkingDir: '/wrong', ExposedPorts: { '1/tcp': {} }, Labels: { other: 'private' },
    Volumes: { '/data': {} }, Healthcheck: { Test: ['NONE'] }, StopSignal: 'SIGKILL',
    AttachStdout: true, Tty: true, OnBuild: ['RUN wrong'], Shell: ['/wrong'],
    NetworkDisabled: true, StopTimeout: 99, ArgsEscaped: true, FutureRuntimeField: 'private' };
  for (const [key, value] of Object.entries(mutations)) {
    assert.deepEqual(runtimeConfigDifferences(moby28.archive, { ...moby28.inspect, [key]: value }), [key]);
  }
  // Ordered arrays and present-null/empty values remain distinct.
  assert.deepEqual(runtimeConfigDifferences({ Cmd: ['a', 'b'] }, { Cmd: ['b', 'a'] }), ['Cmd']);
  assert.deepEqual(runtimeConfigDifferences({}, { Cmd: [] }), ['Cmd']);
  assert.deepEqual(runtimeConfigDifferences({}, { User: null }), ['User']);
  assert.throws(() => runtimeConfigDifferences(null, {}), /Invalid runtime/);
});
test('mismatch diagnostics contain only allowlisted field names and no runtime values', () => {
  const changed = JSON.parse(inspected);
  changed[0].Config.Env = ['TOKEN=private-value'];
  changed[0].Config['secret-key-value'] = 'private-value';
  const fake = (binary, args) => binary === 'docker' ? JSON.stringify(changed)
    : args.at(-1) === 'manifest.json'
      ? JSON.stringify([{ Config: config.slice(7) + '.json', RepoTags: [image], Layers: [] }]) : configBytes;
  assert.throws(() => archiveConfig('fixture.tar', image, source, {}, fake), error => {
    assert.match(error.message, /Env/);
    assert.match(error.message, /\(unknown\)/);
    assert(!error.message.includes('private-value') && !error.message.includes('secret-key-value'));
    return true;
  });
});

test('real tar extraction hashes the saved config bytes before any import', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'autopcr-archive-test-'));
  try {
    fs.writeFileSync(path.join(dir, config.slice(7) + '.json'), configBytes);
    fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify([{ Config: config.slice(7) + '.json', RepoTags: [image], Layers: [] }]));
    const archive = path.join(dir, 'image.tar');
    assert.equal(spawnSync('tar', ['-cf', archive, '-C', dir, 'manifest.json', config.slice(7) + '.json']).status, 0);
    assert.equal(archiveConfig(archive, image, source, process.env, (binary, args, env) => binary === 'docker' ? inspected : command(binary, args, env)), config);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
