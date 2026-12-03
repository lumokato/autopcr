"""Exercise the Dokploy release gate with an injected API; never contact Dokploy."""
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'a' * 40
DIGEST = 'sha256:' + 'b' * 64
IMAGE = 'docker.at.lineskys.com:2678/multica/autopcr@' + DIGEST
CONFIG = 'sha256:' + 'f' * 64
OTHER = 'sha256:' + '1' * 64
OLD_CONFIG = 'sha256:' + '0' * 64
FALLBACK = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:002ab1c19cf1dfa04457ed04541cd560f11ec346a9c3364a2ea314fca2286927'
IMAGE_B = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:' + 'c' * 64
IMAGE_A = 'docker.at.lineskys.com:2678/multica/autopcr@sha256:' + 'd' * 64
# Each registry digest resolves to its own manifest config; the container reports the latter.
FALLBACK_CONFIG = 'sha256:' + '9' * 64
# Bootstrap config the script seeds for the pinned digest when no confirmed config is stored.
BOOTSTRAP_CONFIG = 'sha256:d7d7e0553fd671416450b68dce67c6a0916bdca22189963645a7cfaf037ca747'
A_CONFIG = 'sha256:' + '1' * 64
B_CONFIG = 'sha256:' + '2' * 64

HARNESS = r'''
import {release} from './scripts/ci-deploy.mjs';
const scenario = JSON.parse(process.argv[1]);
const calls = [];
let state = {
  composeId: 'rjd_dPj1zszfFF2ocA55v', appName: 'autopcr-uk03-go8dtu',
  sourceType: 'git', customGitBranch: 'main', composePath: './docker-compose.yaml',
  composeStatus: 'done', env: scenario.env ?? 'AUTOPCR_CRON_ENABLED=true\n', autoDeploy: true,
  ...scenario.compose,
};
let deployed = false;
let containerId = 'oldctr';
let deployBody = null;
const request = async (path, body) => {
  const op = path.split('?')[0];
  calls.push({op, body});
  if (op === 'compose.one') return {...state};
  if (op === 'compose.update') {
    state = {...state, env: body.env, ...(scenario.driftField ? {[scenario.driftField]: 'mutated'} : {})};
    return {};
  }
  if (op === 'compose.deploy') {
    if (scenario.deployHttpError) throw new Error('compose.deploy HTTP 500; read deployment state before retrying');
    deployed = true;
    deployBody = body;
    if (!scenario.noRecreate) containerId = 'newctr';
    return scenario.deployResponse || {};
  }
  if (op === 'trpc/docker.getContainersByAppNameMatch') {
    return {result: {data: {json: [{containerId, state: 'running', name: 'autopcr'}]}}};
  }
  if (op === 'trpc/docker.getConfig') {
    // A recreated container can still run the old image: that must not count as success.
    const image = scenario.runningImage ?? (deployed ? 'IMAGE_CONFIG_PLACEHOLDER' : 'OLD_CONFIG_PLACEHOLDER');
    const revision = scenario.runningRevision ?? 'SOURCE_PLACEHOLDER';
    return {result: {data: {json: {Image: image, Config: {Labels: {'org.opencontainers.image.revision': revision}}, RestartCount: 0, State: {Running: scenario.containerStopped ? false : true}}}}};
  }
  if (op === 'trpc/deployment.readLogs') {
    const line = scenario.logLine || 'Initializing deployment\nImage x Error unauthorized: unauthorized to access repository: multica/autopcr, action: pull\n';
    return {result: {data: {json: line}}};
  }
  if (op === 'trpc/deployment.allByCompose') {
    if (scenario.driftField) return {result: {data: {json: []}}};
    const started = deployed && !scenario.deploymentNeverAppears;
    const items = [{deploymentId: 'old', status: 'done', createdAt: '2026-11-13T09:59:38.707Z', description: 'manual'}];
    if (started) {
      if (scenario.twoDeployments) items.push({deploymentId: 'other', status: 'running', createdAt: '2026-11-13T14:00:01.000Z', description: 'Commit: manual'});
      items.push({
        deploymentId: scenario.recordId || 'new1',
        status: scenario.deployStatus || 'done',
        errorMessage: scenario.errorMessage || null,
        createdAt: '2026-11-13T14:00:00.000Z',
        description: 'Commit: ' + 'SOURCE_PLACEHOLDER',
      });
    }
    return {result: {data: {json: items}}};
  }
  throw new Error('unexpected ' + op);
};
let clock = Date.parse('2026-11-13T14:00:00.000Z');
const env = {GITHUB_REF: 'refs/heads/main', SOURCE_COMMIT: scenario.envSource ?? 'SOURCE_PLACEHOLDER', DOKPLOY_EXPECTED_GIT_URL: scenario.expectedGitUrl};
const receipt = {
  source_sha: scenario.source ?? 'SOURCE_PLACEHOLDER',
  image: scenario.image ?? 'IMAGE_PLACEHOLDER',
  image_config: scenario.imageConfig ?? 'IMAGE_CONFIG_PLACEHOLDER',
};
try {
  const result = await release({env, receipt, request, rollback: scenario.rollback === true,
    now: () => clock, sleep: async () => { clock += 10000; }, timeoutMs: 30000});
  console.log(JSON.stringify({ok: true, result, calls, env: state.env, containerId}));
} catch (error) {
  console.log(JSON.stringify({ok: false, error: error.message, calls, env: state.env, containerId}));
}
'''.replace('IMAGE_CONFIG_PLACEHOLDER', CONFIG).replace('OLD_CONFIG_PLACEHOLDER', OLD_CONFIG) \
   .replace('IMAGE_PLACEHOLDER', IMAGE).replace('SOURCE_PLACEHOLDER', SOURCE)


class ReleaseGate(unittest.TestCase):
    def run_scenario(self, **scenario):
        result = subprocess.run(['node', '--input-type=module', '-e', HARNESS, json.dumps(scenario)],
                                cwd=ROOT, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def ops(self, outcome):
        return [c['op'] for c in outcome['calls']]

    def env_lines(self, outcome):
        return outcome['env'] + '\n'

    def test_github_source_gate_rejects_old_repository_before_writes(self):
        outcome = self.run_scenario(expectedGitUrl='https://github.com/lumokato/autopcr.git',
                                    compose={'customGitUrl': 'https://git.at.lineskys.com:2678/lumokato/autopcr.git'})
        self.assertFalse(outcome['ok'])
        self.assertEqual(self.ops(outcome), ['compose.one'])

    def test_wrong_runtime_revision_never_updates_confirmed_recovery(self):
        outcome = self.run_scenario(runningRevision='9' * 40)
        self.assertFalse(outcome['ok'])
        self.assertIn('revision differs', outcome['error'])
        self.assertEqual(self.ops(outcome).count('compose.update'), 1)
        self.assertNotIn('AUTOPCR_CONFIRMED_IMAGE=', outcome['env'])

    def test_ghcr_release_keeps_harbor_recovery_point(self):
        image = 'ghcr.io/lumokato/autopcr@' + DIGEST
        outcome = self.run_scenario(image=image)
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result']['confirmed_image'], image)
        self.assertEqual(outcome['result']['previous_image'], FALLBACK)

    def test_main_deploys_verified_digest_after_binding_deployment(self):
        outcome = self.run_scenario()
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result']['image'], IMAGE)
        self.assertEqual(outcome['result']['deployment_id'], 'new1')
        self.assertEqual(outcome['result']['container_image'], CONFIG)
        self.assertEqual(outcome['result']['previous_image'], FALLBACK)
        self.assertEqual(outcome['result']['confirmed_image'], IMAGE)
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_CONFIG=' + CONFIG, self.env_lines(outcome))
        self.assertIn('AUTOPCR_PREVIOUS_IMAGE=' + FALLBACK, self.env_lines(outcome))
        self.assertIn('AUTOPCR_PREVIOUS_CONFIG=' + BOOTSTRAP_CONFIG, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CRON_ENABLED=true', self.env_lines(outcome))
        # Never claim success before the container inspect matches the receipt.
        ops = self.ops(outcome)
        self.assertLess(ops.index('compose.deploy'), len(ops) - 1 - ops[::-1].index('trpc/docker.getConfig'))

    def test_feature_branch_writes_nothing(self):
        program = HARNESS.replace("GITHUB_REF: 'refs/heads/main'", "GITHUB_REF: 'refs/heads/feature'")
        result = subprocess.run(['node', '--input-type=module', '-e', program, '{}'], cwd=ROOT,
                                text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        outcome = json.loads(result.stdout)
        self.assertEqual(outcome['result'], {'skipped': 'non-main ref'})
        self.assertEqual(outcome['calls'], [])

    def test_recreated_container_running_old_image_fails(self):
        outcome = self.run_scenario(runningImage=OLD_CONFIG)
        self.assertFalse(outcome['ok'])
        self.assertIn('is not the verified image', outcome['error'])
        # The recovery point must not have been promoted by this failed attempt.
        self.assertNotIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE, self.env_lines(outcome))

    def test_ambiguous_deployments_fail_instead_of_guessing(self):
        # A record that this run did not create (Dokploy rewrites title/description) plus our
        # own would leave two candidates; the run must refuse rather than pick one.
        outcome = self.run_scenario(twoDeployments=True)
        self.assertFalse(outcome['ok'])
        self.assertIn('refusing to guess', outcome['error'])

    def test_missing_deployment_record_fails(self):
        outcome = self.run_scenario(deploymentNeverAppears=True)
        self.assertFalse(outcome['ok'])
        self.assertIn('No deployment from this run was created', outcome['error'])

    def test_stopped_container_fails(self):
        outcome = self.run_scenario(containerStopped=True)
        self.assertFalse(outcome['ok'])
        self.assertIn('not running', outcome['error'])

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

    def test_receipt_without_image_config_is_refused(self):
        outcome = self.run_scenario(imageConfig='latest')
        self.assertFalse(outcome['ok'])
        self.assertIn('image config digest', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))

    def test_unrelated_field_drift_blocks_deploy(self):
        outcome = self.run_scenario(driftField='composeFile')
        self.assertFalse(outcome['ok'])
        self.assertIn('unrelated fields', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))

    def test_failed_deployment_keeps_recovery_point(self):
        start = 'AUTOPCR_IMAGE=' + IMAGE_B + '\nAUTOPCR_CONFIRMED_IMAGE=' + IMAGE_A + '\nAUTOPCR_PREVIOUS_IMAGE=' + FALLBACK + '\n'
        outcome = self.run_scenario(deployStatus='error', env=start)
        self.assertFalse(outcome['ok'])
        self.assertIn('deployment failed', outcome['error'])
        self.assertIn('unauthorized to access repository', outcome['error'])
        self.assertIn('AUTOPCR_PREVIOUS_IMAGE=' + FALLBACK, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE_A, self.env_lines(outcome))
        # A failed attempt writes neither the recovery point nor its config.
        self.assertNotIn('AUTOPCR_PREVIOUS_CONFIG=', self.env_lines(outcome))
        self.assertNotIn('AUTOPCR_CONFIRMED_CONFIG=', self.env_lines(outcome))

    def test_repeat_of_confirmed_candidate_keeps_older_recovery_point(self):
        start = 'AUTOPCR_IMAGE=' + IMAGE + '\nAUTOPCR_CONFIRMED_IMAGE=' + IMAGE + '\nAUTOPCR_PREVIOUS_IMAGE=' + IMAGE_A + '\n'
        outcome = self.run_scenario(env=start)
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertIn('AUTOPCR_PREVIOUS_IMAGE=' + IMAGE_A, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE, self.env_lines(outcome))

    def test_rollback_succeeds_only_running_the_recovery_target(self):
        start = ('AUTOPCR_IMAGE=' + IMAGE + '\nAUTOPCR_CONFIRMED_IMAGE=' + IMAGE
                 + '\nAUTOPCR_CONFIRMED_CONFIG=' + CONFIG
                 + '\nAUTOPCR_PREVIOUS_IMAGE=' + FALLBACK + '\nAUTOPCR_PREVIOUS_CONFIG=' + FALLBACK_CONFIG + '\n')
        outcome = self.run_scenario(rollback=True, env=start, runningImage=FALLBACK_CONFIG)
        self.assertTrue(outcome['ok'], outcome.get('error'))
        self.assertEqual(outcome['result']['image'], FALLBACK)
        self.assertEqual(outcome['result']['container_image'], FALLBACK_CONFIG)
        self.assertEqual(outcome['result']['image_config'], FALLBACK_CONFIG)
        self.assertIn('AUTOPCR_IMAGE=' + FALLBACK, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + FALLBACK, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_CONFIG=' + FALLBACK_CONFIG, self.env_lines(outcome))
        self.assertIn('AUTOPCR_PREVIOUS_IMAGE=' + IMAGE, self.env_lines(outcome))

    def test_rollback_still_running_old_image_fails(self):
        # Container recreated, deployment done, but the old image is still the one running:
        # "different from before" would have accepted this, comparing against the target config
        # does not.
        start = ('AUTOPCR_IMAGE=' + IMAGE_B + '\nAUTOPCR_CONFIRMED_IMAGE=' + IMAGE_B
                 + '\nAUTOPCR_CONFIRMED_CONFIG=' + B_CONFIG
                 + '\nAUTOPCR_PREVIOUS_IMAGE=' + FALLBACK + '\nAUTOPCR_PREVIOUS_CONFIG=' + FALLBACK_CONFIG + '\n')
        outcome = self.run_scenario(rollback=True, env=start, runningImage=B_CONFIG)
        self.assertFalse(outcome['ok'])
        self.assertIn('is not the verified image', outcome['error'])
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE_B, self.env_lines(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_CONFIG=' + B_CONFIG, self.env_lines(outcome))
        self.assertIn('AUTOPCR_PREVIOUS_IMAGE=' + FALLBACK, self.env_lines(outcome))
        self.assertIn('AUTOPCR_PREVIOUS_CONFIG=' + FALLBACK_CONFIG, self.env_lines(outcome))

    def test_rollback_without_verified_target_config_refuses(self):
        start = ('AUTOPCR_IMAGE=' + IMAGE + '\nAUTOPCR_CONFIRMED_IMAGE=' + IMAGE
                 + '\nAUTOPCR_CONFIRMED_CONFIG=' + CONFIG + '\nAUTOPCR_PREVIOUS_IMAGE=' + FALLBACK + '\n')
        outcome = self.run_scenario(rollback=True, env=start, runningImage=FALLBACK_CONFIG)
        self.assertFalse(outcome['ok'])
        self.assertIn('No verified image config recorded', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))
        self.assertNotIn('compose.update', self.ops(outcome))
        self.assertIn('AUTOPCR_CONFIRMED_IMAGE=' + IMAGE, self.env_lines(outcome))

    def test_rollback_without_recovery_point_refuses(self):
        outcome = self.run_scenario(rollback=True, env='AUTOPCR_IMAGE=' + IMAGE + '\n')
        self.assertFalse(outcome['ok'])
        self.assertIn('No recovery point', outcome['error'])
        self.assertNotIn('compose.deploy', self.ops(outcome))


    def test_explicit_deployment_id_is_never_substituted(self):
        # Dokploy returned an id; a different new record finishing must not be accepted.
        outcome = self.run_scenario(deployResponse={'deploymentId': 'expected-but-missing'})
        self.assertFalse(outcome['ok'])
        self.assertIn('never appeared', outcome['error'])
        self.assertNotIn('AUTOPCR_CONFIRMED_IMAGE=', self.env_lines(outcome))

    def test_failure_detail_redacts_url_credentials(self):
        outcome = self.run_scenario(deployStatus='error',
                                    errorMessage='Error https://bot:hunter2@example.invalid/repo failed to clone')
        self.assertFalse(outcome['ok'])
        self.assertNotIn('hunter2', outcome['error'])
        self.assertIn('***@', outcome['error'])
        self.assertIn('category:', outcome['error'])

    def test_failure_detail_redacts_log_secrets(self):
        outcome = self.run_scenario(deployStatus='error',
                                    logLine='Error https://bot:hunter2@example.invalid/repo failed?token=abc123 '
                                            + 'Authorization: Bearer zzz999 \n')
        self.assertFalse(outcome['ok'])
        for secret in ('hunter2', 'abc123', 'zzz999'):
            self.assertNotIn(secret, outcome['error'])


class ManifestReceipt(unittest.TestCase):
    def record(self, body, image_id=None, asset='d' * 64, repository='docker.at.lineskys.com:2678/multica/autopcr'):
        program = ('import {recordManifest} from "./scripts/ci-deploy.mjs";'
                   'const m=' + json.dumps(body) + ';'
                   'try{console.log(JSON.stringify(recordManifest(m,"' + SOURCE + '","'
                   + (image_id or CONFIG) + '","' + asset + '",' + json.dumps(repository) + '))) }'
                   'catch(e){console.log(JSON.stringify({error:e.message}))}')
        result = subprocess.run(['node', '--input-type=module', '-e', program], cwd=ROOT, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @staticmethod
    def inspected(v2=None, oci=None, descriptor=None):
        """Replicates docker manifest inspect --verbose output for either media type."""
        body = {'Ref': 'docker.at.lineskys.com:2678/multica/autopcr:c7c4a117ffb0',
                'Descriptor': {'digest': 'sha256:' + 'e' * 64,
                               'platform': {'architecture': 'arm64', 'os': 'linux'}},
                'Raw': '{"schemaVersion":2}'}
        if descriptor:
            body['Descriptor'].update(descriptor)
        if v2 is not None:
            body['SchemaV2Manifest'] = {'schemaVersion': 2, 'config': {'digest': v2}}
        if oci is not None:
            body['OCIManifest'] = {'schemaVersion': 2,
                                   'mediaType': 'application/vnd.oci.image.manifest.v1+json',
                                   'config': {'digest': oci}}
        return body

    def test_github_repository_receipt_and_foreign_registry_rejection(self):
        receipt = self.record(self.inspected(v2=CONFIG), repository='ghcr.io/lumokato/autopcr')
        self.assertEqual(receipt['image'], 'ghcr.io/lumokato/autopcr@sha256:' + 'e' * 64)
        for repository in ['ghcr.io/other/autopcr', 'https://ghcr.io/lumokato/autopcr', 'ghcr.io/lumokato/autopcr:latest']:
            self.assertEqual(self.record(self.inspected(v2=CONFIG), repository=repository)['error'], 'Unexpected image repository')

    def test_derives_immutable_reference_from_registry_digest(self):
        receipt = self.record(self.inspected(v2=CONFIG))
        self.assertEqual(receipt['image'], 'docker.at.lineskys.com:2678/multica/autopcr@sha256:' + 'e' * 64)
        self.assertEqual(receipt['source_sha'], SOURCE)
        self.assertEqual(receipt['image_config'], CONFIG)

    def test_accepts_oci_manifest_exported_by_containerd_store(self):
        # Shape observed in job 3964: Ref/Descriptor/Raw/OCIManifest, no SchemaV2Manifest.
        receipt = self.record(self.inspected(oci=CONFIG))
        self.assertEqual(receipt['image'], 'docker.at.lineskys.com:2678/multica/autopcr@sha256:' + 'e' * 64)
        self.assertEqual(receipt['image_config'], CONFIG)

    def test_rejects_manifest_without_config_descriptor(self):
        receipt = self.record(self.inspected())
        self.assertEqual(receipt['error'], 'Registry manifest carries no config descriptor')
        receipt = self.record({'Descriptor': self.inspected()['Descriptor']})
        self.assertEqual(receipt['error'], 'Registry manifest carries no config descriptor')

    def test_rejects_disagreeing_config_descriptors(self):
        receipt = self.record(self.inspected(v2=CONFIG, oci=OTHER), image_id=CONFIG)
        self.assertEqual(receipt['error'], 'Registry manifest config descriptors disagree')

    def test_rejects_malformed_config_digest(self):
        receipt = self.record(self.inspected(v2='not-a-digest'), image_id='not-a-digest')
        self.assertEqual(receipt['error'], 'Invalid registry config digest')

    def test_rejects_non_arm64_registry_platform(self):
        receipt = self.record(self.inspected(v2=CONFIG,
                                             descriptor={'platform': {'architecture': 'amd64', 'os': 'linux'}}))
        self.assertEqual(receipt['error'], 'Registry platform mismatch')

    def test_rejects_registry_config_mismatch(self):
        for body in (self.inspected(v2=CONFIG), self.inspected(oci=CONFIG)):
            with self.subTest(body=sorted(body)):
                receipt = self.record(body, image_id=OTHER)
                self.assertIn('config differs', receipt['error'])


if __name__ == '__main__':
    unittest.main()
