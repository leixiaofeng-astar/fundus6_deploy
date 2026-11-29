#!/usr/bin/env python3
"""Create test-mode Docker settings; optionally enable authentication explicitly."""
import argparse
import os
from pathlib import Path
import secrets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--enable-auth', action='store_true', help='Enable authentication, preserving an existing valid API key')
args = parser.parse_args()
path = Path(__file__).resolve().parents[1] / '.env.docker'
if path.exists() and not args.enable_auth:
    print('Keeping existing .env.docker. Default for an absent FUNDUS_AUTH_ENABLED flag is false.')
else:
    lines = path.read_text().splitlines() if path.exists() else []
    values = dict(line.split('=', 1) for line in lines if '=' in line and not line.lstrip().startswith('#'))
    key = values.get('FUNDUS_API_KEY', '')
    if args.enable_auth and (len(key.strip()) < 24 or key in ('replace-with-a-long-random-secret', 'set-a-private-random-secret')):
        key = secrets.token_urlsafe(32)
    updates = {'FUNDUS_AUTH_ENABLED': 'true' if args.enable_auth else 'false', 'FUNDUS_API_KEY': key}
    for name, value in {'FUNDUS_BIND_ADDRESS':'127.0.0.1','FUNDUS_PORT':'5050','FUNDUS_CPU_THREADS':'2'}.items():
        if name not in values:
            updates[name] = value
    output = []
    for line in lines:
        name = line.split('=',1)[0] if '=' in line and not line.lstrip().startswith('#') else ''
        if name in updates:
            output.append(name+'='+updates.pop(name))
        else:
            output.append(line)
    output.extend(name+'='+value for name,value in updates.items())
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor,'w') as file:
        file.write('\n'.join(output)+'\n')
    os.chmod(path,0o600)
    print('Updated .env.docker: authentication '+('enabled; use its API key in the web UI.' if args.enable_auth else 'disabled for local testing.'))
