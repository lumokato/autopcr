"""Exercise the Dokploy release gate with an injected API; never contact Dokploy."""
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'ci-deploy.mjs'
SOURCE = 'a' * 40
DIGEST = 'sha256:' + 'b' * 64
IMAGE = 'docker.at.lineskys.com:2678/multica/autopcr@' + DIGEST
FALLBACK = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:002ab1c19cf1dfa04457ed04541cd560f11ec346a9c3364a2ea314fca2286927'

HARNESS = r'''
import {release, recordManifest, setEnv, envValue, FALLBACK_IMAGE} from './scripts/ci-deploy.mjs';
const scenario = JSON.parse(process.argv[1]);
const calls = [];
let state = {
  composeId: 'rjd_dPj1zszfFF2ocA55v', appName: 'autopcr-uk03-go8dtu',
  sourceType: 'git', customGitBranch: 'main', composePath: './docker-compose.yaml',
  composeStatus: 'done', env: scenario.env ?? 'AUTOPCR_CRON_ENABLED=true\n', autoDeploy: true,
  deployments: [{deploymentId: 'old', status: 'done', createdAt: '2026-11-13T09:59:38.707Z'}],
  ...scenario.compose,
};
const request = async (path, body) => {
  const op = path.split('?')[0];
  calls.push({op, body});
  if (op === 'compose.one') {
    const drain = calls.filter(c => c.op === 'compose.one').length - 1;
    if (drain > 0 && state.deployments.some(d => d.createdAt >= '2026-11-13T14:00:00.000Z')) {
      const mine = state.deployments.filter(d => d.createdAt >= '2026-11-13T14:00:00.000Z').at(-1);
      mine.status = scenario.deployStatus || 'done';
      return {...state};
    }
    return {...state};
  }
  if (op === 'compose.update') {
    const drifted = scenario.driftField;
    state = {...state, env: body.env, ...(drifted ? {[drifted]: 'mutated'} : {})};
    return {};
  }
  if (op === 'trpc/docker.getContainersByAppNameMatch') {
    const deployed = state.deployments.some(d => d.createdAt >= '2026-11-13T14:00:00.000Z');
    const id = deployed && !scenario.noRecreate ? 'newctr' : 'oldctr';
    return {result: {data: {json: [{containerId: id, state: 'running', name: 'autopcr'}]}}};
  }
  if (op === 'compose.deploy') {
    if (scenario.deployHttpError) { const e = new Error('compose.deploy HTTP 500; read state'); throw e; }
    state.deployments = [...state.deployments, {deploymentId: 'new1', status: 'running', createdAt: '2026-11-13T14:00:00.000Z'}];
    return {};
  }
  throw new Error('unexpected ' + op);
};
let clock = Date.parse('2026-11-13T14:00:00.000Z');
const env = {GITHUB_REF: 'refs/heads/main', SOURCE_COMMIT: scenario.envSource ?? 'SOURCE_PLACEHOLDER'};
const receipt = {source_sha: scenario.source ?? 'SOURCE_PLACEHOLDER', image: scenario.image ?? 'IMAGE_PLACEHOLDER'};
try {
  const result = await release({env, receipt, request, rollback: scenario.rollback === true,
    now: () => clock, sleep: async () => { clock += 10000; }, timeoutMs: 30000});
  console.log(JSON.stringify({ok: true, result, calls, env: state.env, deployments: state.deployments}));
} catch (error) {
  console.log(JSON.stringify({ok: false, error: error.message, calls, env: state.env}));
}
'''.replace('IMAGE_PLACEHOLDER', IMAGE).replace('SOURCE_PLACEHOLDER', SOURCE)


class ReleaseGate(unittest.TestCase):
    def run_scenario(self, **scenario):
        result = subprocess.run(['node', '--input-type=module', '-e', HARNESS, json.dumps(scenario)],
                                cwd=ROOT, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def ops(self, outcome):
        return [c['op'] for c in outcome['calls']]

    def test_main_deploys_verified_digest_and_waits_for_completion(self):
        outcome = self.run_scenario()
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result']['image'], IMAGE)
        self.assertEqual(outcome['result']['previous_image'], FALLBACK)
        self.assertEqual(outcome['result']['deployment_id'], 'new1')
        self.assertEqual(self.ops(outcome), ['compose.one', 'compose.update', 'compose.one',
                                             'trpc/docker.getContainersByAppNameMatch', 'compose.deploy',
                                             'compose.one', 'trpc/docker.getContainersByAppNameMatch'])
        self.assertIn('AUTOPCR_IMAGE=' + IMAGE, outcome['env'] + '\n')
        self.assertIn('AUTOPCR_CRON_ENABLED=true', outcome['env'] + '\n')
        self.assertEqual(outcome['result']['container_id'], 'newctr')

    def test_feature_branch_writes_nothing(self):
        program = HARNESS.replace("GITHUB_REF: 'refs/heads/main'", "GITHUB_REF: 'refs/heads/feature'")
        result = subprocess.run(['node', '--input-type=module', '-e', program, '{}'], cwd=ROOT,
                                text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        outcome = json.loads(result.stdout)
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result'], {'skipped': 'non-main ref'})
        self.assertEqual(outcome['calls'], [])

    def test_receipt_from_another_commit_is_refused(self):
        outcome = self.run_scenario(source='c' * 40, envSource=SOURCE)
        self.assertFalse(outcome['ok'])
        self.assertIn('differs from the pushed SHA', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))

    def test_digest_reference_is_required(self):
        outcome = self.run_scenario(image='docker.at.lineskys.com:2678/multica/autopcr:latest')
        self.assertFalse(outcome['ok'])
        self.assertIn('immutable', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))

    def test_unchanged_container_is_treated_as_failed_deploy(self):
        outcome = self.run_scenario(noRecreate=True)
        self.assertFalse(outcome['ok'])
        self.assertIn('not recreated', outcome['error'])

    def test_failed_deployment_is_reported(self):
        outcome = self.run_scenario(deployStatus='error')
        self.assertFalse(outcome['ok'])
        self.assertIn('deployment failed', outcome['error'])

    def test_unrelated_field_drift_blocks_deploy(self):
        outcome = self.run_scenario(driftField='composeFile')
        self.assertFalse(outcome['ok'])
        self.assertIn('unrelated fields', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))

    def test_rollback_uses_recorded_previous_image(self):
        outcome = self.run_scenario(rollback=True, env='AUTOPCR_IMAGE=' + IMAGE + '\nAUTOPCR_PREVIOUS_IMAGE=' + FALLBACK + '\n')
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result']['image'], FALLBACK)
        self.assertIn('AUTOPCR_IMAGE=' + FALLBACK, outcome['env'] + '\n')


class ManifestReceipt(unittest.TestCase):
    def record(self, manifest, image_id=None, asset='d' * 64):
        program = ('import {recordManifest} from "./scripts/ci-deploy.mjs";'
                   'const base={Descriptor:{digest:"sha256:' + 'e' * 64 + '",platform:{architecture:"arm64",os:"linux"}},'
                   'SchemaV2Manifest:{config:{digest:"sha256:' + 'f' * 64 + '"}}};'
                   'const m=' + json.dumps(manifest) + ';'
                   'const merged={Descriptor:{...base.Descriptor,...m.Descriptor},SchemaV2Manifest:{config:{...base.SchemaV2Manifest.config,...m.config}}};'
                   'try{console.log(JSON.stringify(recordManifest(merged,"' + SOURCE + '","' + (image_id or 'sha256:' + 'f' * 64) + '","' + asset + '"))) }'
                   'catch(e){console.log(JSON.stringify({error:e.message}))}')
        result = subprocess.run(['node', '--input-type=module', '-e', program], cwd=ROOT, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_derives_immutable_reference_from_registry_digest(self):
        receipt = self.record({})
        self.assertEqual(receipt['image'], 'docker.at.lineskys.com:2678/multica/autopcr@sha256:' + 'e' * 64)
        self.assertEqual(receipt['source_sha'], SOURCE)

    def test_rejects_non_arm64_registry_platform(self):
        receipt = self.record({'Descriptor': {'platform': {'architecture': 'amd64', 'os': 'linux'}}})
        self.assertEqual(receipt['error'], 'Registry platform mismatch')

    def test_rejects_registry_config_mismatch(self):
        receipt = self.record({}, image_id='sha256:' + '1' * 64)
        self.assertIn('config differs', receipt['error'])


if __name__ == '__main__':
    unittest.main()
