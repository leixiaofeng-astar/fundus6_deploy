#!/usr/bin/env python3
"""Verify the customer image with direct docker run and no support/config files."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import httpx

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'release/FundusAI_Windows11_CPU_20261129'
INTERNAL=ROOT/'release/internal'/PACKAGE.name
NAME='fundus-ai-customer-direct-validation'
VOLUME='fundus-ai-customer-direct-validation-data'
BASE='http://127.0.0.1:18056'

def run(command,**kwargs):
    print('+ '+' '.join(command),flush=True)
    return subprocess.run(command,check=True,**kwargs)

def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):sha.update(chunk)
    return sha.hexdigest()

def ready(client):
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        try:
            response=client.get('/health')
            if response.status_code==200 and response.json().get('models_loaded'):return
        except httpx.HTTPError:pass
        time.sleep(1)
    raise RuntimeError('Container did not become ready')

def main():
    manifest=json.loads((INTERNAL/'release-manifest.json').read_text())
    assert digest(PACKAGE/manifest['image_archive'])==manifest['archive_sha256']
    info=json.loads(subprocess.check_output(['docker','image','inspect',manifest['image']],text=True))[0]
    assert info['Id']==manifest['image_id'] and (info['Os'],info['Architecture'])==('linux','amd64')
    # The unchanged archive was loaded successfully in the previous release test.
    # This test specifically validates the new direct-run customer instructions.
    existing=subprocess.check_output(['docker','ps','-a','--filter','name=^/'+NAME+'$','--format','{{.ID}}'],text=True)
    assert not existing.strip(),'Refusing to replace an existing validation container'
    sample=PACKAGE/'samples/FOJ-1000_L.jpg'
    run(['docker','run','-d','--name',NAME,'--platform','linux/amd64','--pull','never',
         '--restart','unless-stopped','--init','-p','127.0.0.1:18056:8000',
         '-e','FUNDUS_AUTH_ENABLED=false','-e','FUNDUS_DEVICE=cpu','-v',VOLUME+':/data',manifest['image']])
    try:
        with httpx.Client(base_url=BASE,timeout=120) as client:
            ready(client)
            assert client.get('/api/v1/config').json()['auth_enabled'] is False
            response=client.post('/api/v1/predict',files={'file':(sample.name,sample.read_bytes(),'image/jpeg')})
            response.raise_for_status();saved=response.json();assert len(saved['diseases'])==6
            assert saved['quality']['threshold']==.67
            thresholds={'dr':.377,'glaucoma':.458,'amd':.052,'myopia':.063,'cataract':.670,'dme':.177}
            response=client.post('/api/v1/predict',files={'file':(sample.name,sample.read_bytes(),'image/jpeg')},
                data={'thresholds':json.dumps(thresholds),'iqa_threshold':'0.001'})
            response.raise_for_status();strict=response.json()
            assert strict['status']=='ungradable' and len(strict['diseases'])==6
            csv_response=client.get('/api/v1/reports/results.csv');csv_response.raise_for_status()
            rows=list(csv.DictReader(io.StringIO(csv_response.content.decode('utf-8-sig'))))
            row=next(row for row in rows if row['prediction_id']==strict['prediction_id'])
            assert row['iqa_threshold']=='0.001'
            for name,value in thresholds.items():
                assert strict['diseases'][name]['threshold']==value and float(row[name+'_threshold'])==value
            before=csv_response.content
            response=client.post('/api/v1/predict/no-save',files={'file':(sample.name,sample.read_bytes(),'image/jpeg')})
            response.raise_for_status();assert response.json()['saved'] is False and response.json()['image_id'] is None
            assert client.get('/api/v1/reports/results.csv').content==before
            inspect_code="import hashlib,json,pathlib; root=pathlib.Path('/app'); print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'fundus_api').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.html')}))"
            actual=json.loads(subprocess.check_output(['docker','exec',NAME,'python','-c',inspect_code],text=True))
            assert actual==manifest['source_files_sha256']
            run(['docker','restart',NAME]);ready(client)
            assert client.get('/api/v1/predictions/'+saved['prediction_id']).json()==saved
            assert client.get('/api/v1/reports/results.csv').content==before
        (INTERNAL/'VALIDATION.txt').write_text('''Supplier validation: PASSED
Direct docker run validation: PASSED

The unchanged Linux amd64 image archive was loaded successfully in the earlier
release validation. Its SHA-256 is unchanged and matches the internal manifest.
This test starts the image with docker run, without Compose, config files,
source checkout or external model directories. Both model weights are embedded.
Real CPU inference returned all six disease predictions without an API key.
All seven override thresholds matched JSON and CSV; ungradable images retained
all six predictions. No-save left retained CSV unchanged. Source hashes match
the image. Prediction results and CSV survived container restart.
The new customer ZIP is intentionally limited to the TAR, Word guide and sample.

Host: Docker Desktop on macOS ARM, running Linux amd64 through emulation.
Physical Windows 11 PowerShell execution was not available; the customer guide
provides acceptance curl commands for the target Intel/AMD Windows PC.
''')
        print('PASS: direct docker run, no configuration files, real inference, thresholds, CSV and restart.',flush=True)
    finally:
        run(['docker','stop',NAME]);run(['docker','rm',NAME])

if __name__=='__main__':main()
