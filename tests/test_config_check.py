import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from autopcr.config_check import check, pool


class ConfigCheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.user = self.root / 'http_server' / '12345'
        self.user.mkdir(parents=True)
        (self.user / 'secret').write_text('{"password":"fixture"}')
        (self.root / 'db').mkdir()
        (self.root / 'log').mkdir()
        self.env = {'AUTOPCR_CACHE_DIR': temp.name, 'AUTOPCR_LOG_DIR': str(self.root / 'log')}
        self.data = {'username': 'fixture-login', 'password': 'fixture-password'}
        self.save()

    def save(self, alias='one'):
        (self.user / (alias + '.json')).write_text(json.dumps(self.data))

    def run_cli(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith('AUTOPCR_')}
        return subprocess.run([sys.executable, '-B', '-m', 'autopcr', 'config', 'check'],
                              env={**env, **self.env}, capture_output=True, text=True)

    def test_valid_cli_is_read_only(self):
        (self.user / 'BATCH_RUNNER.json').write_text('{}')
        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.root.rglob('*')}
        before = snapshot()
        result = self.run_cli()
        self.assertEqual((result.returncode, result.stdout.strip()), (0, 'OK 配置校验通过'))
        self.assertEqual(snapshot(), before)

    def test_missing_wrong_type_empty_and_format(self):
        for field, value in [('password', None), ('username', 123), ('username', ' '),
                             ('username', 'bad\nname'), ('channel', []), ('config', 'on'),
                             ('config', {'jjc_daily': 1}), ('config', {'clanbattle_run_cron1': 'false'})]:
            with self.subTest(field=field, value=value):
                self.data = {'username': 'fixture-login', 'password': 'fixture-password'}
                if value is None:
                    del self.data[field]
                else:
                    self.data[field] = value
                self.save()
                self.assertTrue(any(level == 'ERROR' and field in msg for level, msg in check(self.env)))

    def test_batch_file_and_cron_switches(self):
        batch = self.user / 'BATCH_RUNNER.json'
        for content, detail in [('{', 'JSON'), ('[]', 'JSON'),
                                ('{"batch_accounts":"one"}', 'batch_accounts'),
                                ('{"config":{"cron6":1}}', 'config.cron6')]:
            with self.subTest(content=content):
                batch.write_text(content)
                result = self.run_cli()
                self.assertEqual(result.returncode, 1)
                self.assertIn('BATCH_RUNNER', result.stdout)
                self.assertIn(detail, result.stdout)
        batch.write_text('{"batch_accounts":["one"],"config":{"cron6":false}}')
        self.assertEqual(self.run_cli().returncode, 0)
        for i in range(1, 7):
            key = f'cron{i}'
            with self.subTest(key=key):
                self.data['config'] = {key: 'false'}
                self.save()
                result = self.run_cli()
                self.assertEqual(result.returncode, 1)
                self.assertIn(f'config.{key} 必须为布尔值', result.stdout)

    def test_duplicate_redacted_exit(self):
        self.save('two')
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn('账号重复', result.stdout)
        self.assertNotIn('fixture-', result.stdout + result.stderr)

    def test_bounds_and_notification(self):
        self.env.update(AUTOPCR_SERVER_PORT='65536', AUTOPCR_USE_HTTPS='sometimes',
                        AUTOPCR_PUBLIC_ADDRESS='https://example.com')
        with patch.object(pool, 'MAX_API_RUNNING', 0):
            output = self.run_errors()
        for key in ('MAX_API_RUNNING', 'SERVER_PORT', 'USE_HTTPS', 'PUBLIC_ADDRESS'):
            self.assertIn(key, output)

    def run_errors(self):
        return '\n'.join(msg for level, msg in check(self.env) if level == 'ERROR')

    def test_directory_errors_and_empty_warning(self):
        (self.user / 'one.json').unlink()
        self.assertIn(('WARN', '账号池为空'), check(self.env))
        (self.root / 'db').rmdir()
        (self.root / 'log').rmdir()
        output = self.run_errors()
        self.assertIn('数据库目录', output)
        self.assertIn('日志目录', output)
