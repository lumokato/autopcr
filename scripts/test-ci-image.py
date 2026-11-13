"""Exercise publication gates with isolated shell functions; never contact Docker."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = r'''
git() { printf '%s\n' "$SOURCE_COMMIT"; }
date() {
  test "$TZ" = Asia/Shanghai || return 90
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
docker() {
  printf 'docker %s\n' "$*" >> "$PROBE_DIR/trace"
  case "$1 $2" in
    'image inspect')
      if [[ "$*" = *Architecture* ]]; then printf 'arm64\n';
      else printf '%s\n' "$SOURCE_COMMIT"; fi ;;
    'create '*) printf 'probe-container\n' ;;
    'cp '*)
      if [[ "$2" = *assetmgr.py ]]; then cp autopcr/db/assetmgr.py "$3";
      else printf '<html>probe</html>\n' > "$3"; fi ;;
    'buildx prune') return "$PRUNE_STATUS" ;;
    'login '*) while read -r _; do :; done; return 0 ;;
  esac
}
export -f git date df sha256sum docker
bash scripts/ci-image.sh
'''


class PublicationGates(unittest.TestCase):
    def probe(self, *, disk=52428800, first='08', later='08', prune=0,
              ref='refs/heads/main'):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name in ['date-count', 'df-count']:
                (path / name).write_text('0\n')
            (path / 'trace').touch()
            env = dict(os.environ, PROBE_DIR=folder, AFTER_DISK=str(disk),
                       FIRST_HOUR=first, LATER_HOUR=later, PRUNE_STATUS=str(prune),
                       SOURCE_COMMIT='a' * 40, HARBOR_USERNAME='probe',
                       HARBOR_PASSWORD='probe', GITHUB_REF=ref)
            result = subprocess.run(['bash', '-c', WRAPPER], cwd=ROOT, env=env,
                                    text=True, capture_output=True)
            return result, (path / 'trace').read_text()

    def test_low_disk_after_build_prevents_all_publication(self):
        result, trace = self.probe(disk=40894464)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn('docker buildx build', trace)
        self.assertLess(trace.index('docker buildx prune'), trace.index('df 40894464'))
        self.assertNotIn('docker push', trace)
        self.assertNotIn('docker tag', trace)

    def test_cleanup_failure_prevents_publication(self):
        result, trace = self.probe(prune=4)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('docker push', trace)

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

    def test_window_entered_during_setup_prevents_build(self):
        result, trace = self.probe(first='06', later='07')
        self.assertEqual(result.returncode, 75)
        self.assertNotIn('docker buildx build', trace)
        self.assertNotIn('docker push', trace)

    def test_main_publication_follows_capacity_gate(self):
        result, trace = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(trace.index('docker rm'), trace.index('docker buildx prune'))
        self.assertLess(trace.index('docker buildx prune'), trace.rindex('df 52428800'))
        self.assertLess(trace.rindex('df 52428800'), trace.index('docker push'))
        self.assertEqual(trace.count('docker push'), 2)
        self.assertIn(':latest', trace)

    def test_feature_branch_publishes_only_candidate(self):
        result, trace = self.probe(ref='refs/heads/feature')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(trace.count('docker push'), 1)
        self.assertNotIn(':latest', trace)


if __name__ == '__main__':
    unittest.main()
