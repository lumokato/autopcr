import argparse
import os

from .config_check import check


def main():
    parser = argparse.ArgumentParser(prog='python -m autopcr')
    config = parser.add_subparsers(required=True).add_parser('config', help='配置管理')
    config.add_subparsers(required=True).add_parser('check', help='离线校验当前环境、账号和目录')
    parser.parse_args()
    try:
        results = check(os.environ)
    except (OSError, RuntimeError):
        print('ERROR 配置路径无法访问')
        return 1
    for level, message in results:
        print(level, message)
    return int(any(level == 'ERROR' for level, _ in results))


if __name__ == '__main__':
    raise SystemExit(main())
