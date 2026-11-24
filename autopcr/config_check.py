"""Read-only checks for the settings consumed by the server and account manager."""
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from . import pool_settings as pool

ROOT = Path(__file__).resolve().parent.parent
BOOL_VALUES = {'1', '0', 'yes', 'no', 'on', 'off', 'true', 'false', 't', 'f', 'y', 'n'}
SWITCHES = ('jjc_daily', 'pjjc_daily', 'jjc_reward', 'clan_battle_knive',
            *(f'cron{i}' for i in range(1, 7)),
            *(f'clanbattle_run_cron{i}' for i in range(1, 5)))


def environment_errors(env):
    for suffix in ('SERVER_DEBUG_LOG', 'SERVER_ALLOW_REGISTER', 'USE_HTTPS', 'CRON_ENABLED',
                   'CACHE_CLEANUP_DRY_RUN'):
        key = 'AUTOPCR_' + suffix
        if key in env and env[key].lower() not in BOOL_VALUES:
            yield f'{key} 必须为布尔值'
    for suffix, minimum, maximum in (
        ('SERVER_PORT', 1, 65535), ('CACHE_VERSION_KEEP', 1, None),
        ('CACHE_CLEANUP_INTERVAL_SECONDS', 300, None), ('RESULT_ORPHAN_GRACE_DAYS', 0, None),
        ('RESULT_RETENTION_DAYS', 0, None), ('ARENA_CACHE_MAX_AGE_DAYS', 0, None),
        ('CRON_LOG_MAX_BYTES', 1048576, None),
    ):
        key = 'AUTOPCR_' + suffix
        if key in env:
            try:
                value = int(env[key])
            except ValueError:
                yield f'{key} 必须为整数'
                continue
            if value < minimum or (maximum is not None and value > maximum):
                yield f'{key} 超出范围（最小 {minimum}' + (f'，最大 {maximum}）' if maximum else '）')
    for key in ('CLIENT_POOL_SIZE_MAX', 'CLIENT_POOL_MAX_CLIENT_ALIVE',
                'CLIENT_POOL_MAX_FARMER_CLIENT_ALIVE', 'MAX_API_RUNNING'):
        value = getattr(pool, key)
        if type(value) is not int or value < 1:
            yield f'{key} 必须为正整数'
    address = env.get('AUTOPCR_PUBLIC_ADDRESS')
    if address:
        try:
            parts = urlsplit('//' + address)
            valid = (parts.hostname and not re.search(r'[\s/@?#\\]', address)
                     and not address.endswith(':') and parts.port != 0)
        except ValueError:
            valid = False
        if not valid:
            yield 'AUTOPCR_PUBLIC_ADDRESS 必须为 QQ 通知使用的主机名或主机名加端口'


def read_object(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError
    return value


def account_errors(data, seen):
    name = data.get('username')
    channel = data.get('channel', pool.BSDK)
    if channel not in pool.CHANNEL_OPTION:
        yield 'channel 不在支持的渠道列表中'
    if not isinstance(name, str) or not name.strip():
        yield 'username 必须为非空字符串'
    elif name != name.strip() or not name.isprintable():
        yield 'username 格式非法'
    elif channel in pool.CHANNEL_OPTION:
        identity = (channel, name)
        if identity in seen:
            yield '账号重复（同一渠道和用户名）'
        seen.add(identity)
    if not isinstance(data.get('password'), str) or not data['password']:
        yield 'password 必须为非空字符串'
    yield from module_errors(data)


def module_errors(data):
    config = data.get('config', {})
    if not isinstance(config, dict):
        yield 'config 必须为对象'
    else:
        for key in SWITCHES:
            if key in config and type(config[key]) is not bool:
                yield f'config.{key} 必须为布尔值'


def account_results(root):
    seen = set()
    count = 0
    for index, user in enumerate(sorted(root.iterdir()), 1):
        if not user.is_dir():
            continue
        label = f'用户目录 #{index}'
        if not re.fullmatch(r'g?\d{5,12}', user.name) or user.is_symlink():
            yield 'ERROR', f'{label} 目录名或类型非法'
            continue
        try:
            secret = read_object(user / 'secret')
            if not isinstance(secret.get('password'), str) or not secret['password']:
                yield 'ERROR', f'{label} secret.password 必须为非空字符串'
            if 'clan' in secret and type(secret['clan']) is not bool:
                yield 'ERROR', f'{label} secret.clan 必须为布尔值'
        except (OSError, ValueError, RecursionError):
            yield 'ERROR', f'{label} secret 无法读取为 JSON 对象'
        for path in sorted(user.iterdir()):
            if path.name == 'BATCH_RUNNER.json':
                try:
                    batch = read_object(path)
                    aliases = batch.get('batch_accounts', [])
                    if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
                        yield 'ERROR', f'{label} BATCH_RUNNER.batch_accounts 必须为字符串列表'
                    for detail in module_errors(batch):
                        yield 'ERROR', f'{label} BATCH_RUNNER {detail}'
                except (OSError, ValueError, RecursionError):
                    yield 'ERROR', f'{label} BATCH_RUNNER 无法读取为 JSON 对象'
                continue
            if not path.name.endswith('.json') or path.name.startswith('BATCH_RUNNER'):
                continue
            count += 1
            account = f'{label} 账号 #{count}'
            if not re.fullmatch(r'[^\\|?*/#]{1,32}', path.stem):
                yield 'ERROR', f'{account} 别名格式非法'
            try:
                for detail in account_errors(read_object(path), seen):
                    yield 'ERROR', f'{account} {detail}'
            except (OSError, ValueError, RecursionError):
                yield 'ERROR', f'{account} 无法读取为 JSON 对象'
    if not count:
        yield 'WARN', '账号池为空'


def check(env):
    results = [('ERROR', message) for message in environment_errors(env)]
    cache = Path(env.get('AUTOPCR_CACHE_DIR', ROOT / 'cache')).expanduser()
    config = Path(env.get('AUTOPCR_CONFIG_DIR', cache / 'http_server')).expanduser()
    log = Path(env.get('AUTOPCR_LOG_DIR', ROOT / 'log')).expanduser()
    database = cache / 'db'
    if not log.is_dir() or not os.access(log, os.W_OK | os.X_OK):
        results.append(('ERROR', '日志目录不存在或不可写'))
    if not database.is_dir() or not os.access(database, os.W_OK | os.X_OK | os.R_OK):
        results.append(('ERROR', '数据库目录不存在或不可读写'))
    else:
        for path in database.iterdir():
            if path.suffix == '.db' and (not path.is_file() or not os.access(path, os.R_OK | os.W_OK)):
                results.append(('ERROR', '数据库文件不可读写'))
                break
    try:
        results.extend(account_results(config))
    except OSError:
        results.append(('ERROR', '账号配置目录不存在或不可读'))
    if not any(level == 'ERROR' for level, _ in results):
        results.append(('OK', '配置校验通过'))
    return results
