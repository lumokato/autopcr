"""Exercise publication gates with isolated shell functions; never contact Docker."""
import calendar
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = r'''
git() {
  if [[ "$1" == ls-remote && "$STALE_AFTER_PUBLISH" == 1 && -f "$DOCKER_CONFIG/autopcr-verified-config" ]]; then
    printf '%s\n' "$(printf '0%.0s' {1..40})"
  else
    printf '%s\n' "$SOURCE_COMMIT"
  fi
}
date() {
  test "$TZ" = UTC-8 || return 90
  if [[ "$DATE_STATUS" != 0 ]]; then return "$DATE_STATUS"; fi
  local n
  read -r n < "$PROBE_DIR/date-count"
  printf '%s\n' "$((n + 1))" > "$PROBE_DIR/date-count"
  if [[ "$n" = 0 ]]; then printf '%s\n' "$FIRST_HOUR";
  else printf '%s\n' "$LATER_HOUR"; fi
}
df() {
  local n available
  read -r n < "$PROBE_DIR/df-count"
  printf '%s\n' "$((n + 1))" > "$PROBE_DIR/df-count"
  if [[ "$n" = 0 ]]; then available=52428800; else available=$AFTER_DISK; fi
  printf 'df %s\n' "$available" >> "$PROBE_DIR/trace"
  printf 'Filesystem 1024-blocks Used Available Capacity Mounted\n'
  printf 'testfs 104857600 100 %s 50%% /\n' "$available"
}
sha256sum() { shasum -a 256 "$@"; }
node() {
  printf 'node %s\n' "$*" >> "$PROBE_DIR/trace"
  if [[ "$2" = publish && "$PUBLISH_STATUS" != 0 ]]; then return "$PUBLISH_STATUS"; fi
  if [[ "$2" = promote && "$PROMOTE_STATUS" != 0 ]]; then return "$PROMOTE_STATUS"; fi
  case "$2" in
    publish) printf 'sha256:%s\n' "$(printf 'f%.0s' {1..64})" > "$DOCKER_CONFIG/autopcr-verified-config" ;;
    record)
      if [[ "$6" != "$(< "$DOCKER_CONFIG/autopcr-verified-config")" ]]; then
        printf 'record did not receive the verified archive config\n' >&2
        return 91
      fi
      printf '%s\n' '{"source_sha":"'"$SOURCE_COMMIT"'","image":"docker.at.lineskys.com:2678/multica/autopcr@sha256:'"$(printf 'b%.0s' {1..64})"'"}' | tee "$4" ;;
  esac
  return 0
}
docker() {
  printf 'docker %s\n' "$*" >> "$PROBE_DIR/trace"
  case "$1 $2" in
    'image inspect')
      if [[ "$*" = *Architecture* ]]; then printf 'arm64\n';
      # Containerd image ID is a manifest digest, distinct from config bytes.
      elif [[ "$*" = *'.Id'* ]]; then printf 'sha256:%s\n' "$(printf 'd%.0s' {1..64})";
      else printf '%s\n' "$SOURCE_COMMIT"; fi ;;
    'manifest inspect') printf '%s\n' '{"Descriptor":{"digest":"sha256:'"$(printf 'b%.0s' {1..64})"'","platform":{"architecture":"arm64","os":"linux"}},"SchemaV2Manifest":{"config":{"digest":"sha256:'"$(printf 'f%.0s' {1..64})"'"}}}' ;;
    'create '*) printf 'probe-container\n' ;;
    'cp '*)
      if [[ "$2" = *assetmgr.py ]]; then cp autopcr/db/assetmgr.py "$3";
      else printf '<html>probe</html>\n' > "$3"; fi ;;
    'buildx prune') return "$PRUNE_STATUS" ;;
    'login '*) while read -r _; do :; done; return 0 ;;
  esac
}
export -f git date df sha256sum docker node
bash scripts/ci-image.sh
'''


class PublicationGates(unittest.TestCase):
    def probe(self, *, disk=52428800, first='08', later='08', prune=0,
              ref='refs/heads/main', date_status=0, publish_status=0, promote_status=0, stale=0, deploy='true'):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name in ['date-count', 'df-count']:
                (path / name).write_text('0\n')
            (path / 'trace').touch()
            env = dict(os.environ, PROBE_DIR=folder, AFTER_DISK=str(disk),
                       FIRST_HOUR=first, LATER_HOUR=later, PRUNE_STATUS=str(prune),
                       DATE_STATUS=str(date_status), PUBLISH_STATUS=str(publish_status),
                       PROMOTE_STATUS=str(promote_status), STALE_AFTER_PUBLISH=str(stale),
                       SOURCE_COMMIT='a' * 40, HARBOR_USERNAME='probe',
                       CI_IMAGE_RECEIPT=str(path / 'receipt.json'),
                       HARBOR_PASSWORD='probe', GITHUB_REF=ref, AUTOPCR_DEPLOY=deploy)
            result = subprocess.run(['bash', '-c', WRAPPER], cwd=ROOT, env=env,
                                    text=True, capture_output=True)
            return result, (path / 'trace').read_text()

    def test_low_disk_after_build_prevents_all_publication(self):
        result, trace = self.probe(disk=40894464)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn('docker buildx build', trace)
        self.assertLess(trace.index('docker buildx prune'), trace.index('df 40894464'))
        self.assertNotIn('node scripts/ci-registry.mjs publish', trace)
        self.assertNotIn('docker tag', trace)

    def test_cleanup_failure_prevents_publication(self):
        result, trace = self.probe(prune=4)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('node scripts/ci-registry.mjs publish', trace)

    def test_window_boundaries(self):
        for clock, hour, allowed in [('06:59', '06', True), ('07:00', '07', False),
                                     ('07:59', '07', False), ('08:00', '08', True)]:
            with self.subTest(clock=clock):
                result, trace = self.probe(first=hour, later=hour)
                if allowed:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('docker buildx build', trace)
                else:
                    self.assertEqual(result.returncode, 75)
                    self.assertEqual(trace, '')

    def test_invalid_clock_fails_closed_before_docker(self):
        for hour, status in [('08', 1), ('', 0), ('24', 0), ('7', 0), ('oops', 0)]:
            with self.subTest(hour=hour, status=status):
                result, trace = self.probe(first=hour, date_status=status)
                self.assertEqual(result.returncode, 75, result.stderr)
                self.assertIn('unable to determine Beijing hour', result.stderr)
                self.assertEqual(trace, '')

    def test_runtime_window_function_without_zoneinfo(self):
        script = (ROOT / 'scripts/ci-image.sh').read_text()
        function = script.split('check_window() {', 1)[1].split('\n}', 1)[0]
        # The shim freezes the instant; real date still interprets POSIX TZ.
        for utc, expected in [('2026-12-02 22:59:00', 0),
                              ('2026-12-02 23:00:00', 75),
                              ('2026-12-02 23:59:00', 75),
                              ('2026-12-03 00:00:00', 0)]:
            with self.subTest(utc=utc):
                epoch = str(calendar.timegm(time.strptime(utc, '%Y-%m-%d %H:%M:%S')))
                # macOS date accepts -r; GNU date accepts -d @epoch.
                date_option = ['-r', epoch] if sys.platform == 'darwin' else ['-d', '@' + epoch]
                wrapper = ('date() { command date ' + shlex.join(date_option) + ' "$@"; }\n'
                           + 'check_window() {' + function + '\n}\ncheck_window\n')
                result = subprocess.run(['bash', '-c', wrapper], text=True,
                                        capture_output=True, env=dict(os.environ,
                                        TZDIR='/nonexistent-autopcr-zoneinfo'))
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_base_image_sources_keep_pinned_content(self):
        images = re.findall(r'docker\.m\.daocloud\.io/library/(\S+)',
                            (ROOT / 'Dockerfile').read_text())
        self.assertEqual(images, [
            'node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee',
            'python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370',
            'python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370',
        ])
        script = (ROOT / 'scripts/ci-image.sh').read_text()
        self.assertNotIn('mirror.gcr.io', script)
        self.assertIn('image=docker.m.daocloud.io/moby/buildkit:buildx-stable-1', script)

    def test_window_entered_during_setup_prevents_build(self):
        result, trace = self.probe(first='06', later='07')
        self.assertEqual(result.returncode, 75)
        self.assertNotIn('docker buildx build', trace)
        self.assertNotIn('node scripts/ci-registry.mjs publish', trace)

    def test_main_publication_follows_capacity_gate(self):
        result, trace = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(trace.index('docker rm'), trace.index('docker buildx prune'))
        self.assertLess(trace.index('docker buildx prune'), trace.rindex('df 52428800'))
        self.assertLess(trace.rindex('df 52428800'), trace.index('node scripts/ci-registry.mjs publish'))
        self.assertEqual(trace.count('node scripts/ci-registry.mjs publish'), 1)
        self.assertIn('node scripts/ci-registry.mjs promote', trace)
        self.assertNotIn('docker push', trace)
        self.assertNotIn('docker tag', trace)

    def test_deployment_follows_published_digest_only_on_main(self):
        result, trace = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = trace.index('node scripts/ci-deploy.mjs record')
        deploy = trace.index('node scripts/ci-deploy.mjs deploy')
        self.assertLess(trace.index('node scripts/ci-registry.mjs publish'), record)
        self.assertLess(trace.index('docker manifest inspect'), record)
        self.assertLess(record, deploy)
        # latest may only move after the digest behind it is verified, and the
        # production deployment must wait until every push of this run finished.
        self.assertLess(record, trace.index('node scripts/ci-registry.mjs promote'))
        self.assertLess(trace.index('node scripts/ci-registry.mjs promote'), deploy)

    def test_new_main_after_upload_never_promotes_or_deploys_old_candidate(self):
        result, trace = self.probe(stale=1)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn('node scripts/ci-registry.mjs publish', trace)
        self.assertNotIn('node scripts/ci-registry.mjs promote', trace)
        self.assertNotIn('node scripts/ci-deploy.mjs deploy', trace)

    def test_invalid_deployment_mode_stops_before_any_docker_work(self):
        result, trace = self.probe(deploy='typo')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid AUTOPCR_DEPLOY', result.stderr)
        self.assertEqual(trace, '')

    def test_publish_only_retains_receipt_without_contacting_dokploy(self):
        result, trace = self.probe(deploy='false')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('node scripts/ci-deploy.mjs record', trace)
        self.assertIn('node scripts/ci-registry.mjs promote', trace)
        self.assertNotIn('node scripts/ci-deploy.mjs deploy', trace)

    def test_upload_failures_prevent_deployment(self):
        for publish_status, promote_status in [(1, 0), (0, 1)]:
            result, trace = self.probe(publish_status=publish_status, promote_status=promote_status)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('node scripts/ci-deploy.mjs deploy', trace)
            if publish_status:
                self.assertNotIn('node scripts/ci-registry.mjs promote', trace)
                self.assertNotIn('node scripts/ci-deploy.mjs record', trace)

    def test_feature_branch_never_requests_deployment(self):
        result, trace = self.probe(ref='refs/heads/feature')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('node scripts/ci-deploy.mjs record', trace)
        self.assertNotIn('node scripts/ci-deploy.mjs deploy', trace)

    def test_receipt_records_digest_not_tag(self):
        result, trace = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('sha256:' + 'b' * 64, result.stdout)

    def test_feature_branch_publishes_only_candidate(self):
        result, trace = self.probe(ref='refs/heads/feature')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(trace.count('node scripts/ci-registry.mjs publish'), 1)
        self.assertNotIn('node scripts/ci-registry.mjs promote', trace)


if __name__ == '__main__':
    unittest.main()
