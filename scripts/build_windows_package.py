#!/usr/bin/env python3
"""Build/export a self-contained Linux amd64 CPU image for Windows 11 clients."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'fundus-ai:win11-cpu-20261129'
RUNTIME = 'fundus-ai:win11-runtime-20261129'
ARCHIVE = 'fundus-ai-win11-cpu-amd64.tar'
MODELS = ['weights/mermed6_ep41.pth', 'fundus_IQA/eyeqc_class_model4vit_base_lr1e-06-AUC9988-3DB-statedict.pth']

def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'release/FundusAI_Windows11_CPU_20261129')
    parser.add_argument('--skip-build',action='store_true',help='Export an already built matching customer image')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    internal=output.parent/'internal'/output.name
    internal.mkdir(parents=True,exist_ok=True)
    if not args.skip_build:
        run(['docker','buildx','build','--platform','linux/amd64','--target','base','--load','-t',RUNTIME,str(ROOT)])
        # Do not expose project data, credentials or Git history to the model build context.
        with tempfile.TemporaryDirectory(prefix='fundus-customer-weights-') as staging:
            directory = Path(staging)
            for relative in MODELS:
                source = ROOT/relative
                if not source.is_file() or source.stat().st_size < 1024*1024:
                    raise ValueError('Checkpoint is missing or is not a real model binary: '+relative)
                target = directory/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
            shutil.copyfile(ROOT/'docker/Dockerfile.customer',directory/'Dockerfile')
            run(['docker','buildx','build','--platform','linux/amd64','--load','--build-arg','BASE_IMAGE='+RUNTIME,'-t',IMAGE,str(directory)])
    info = json.loads(subprocess.check_output(['docker','image','inspect',IMAGE],text=True))[0]
    if (info['Os'],info['Architecture']) != ('linux','amd64'):
        raise ValueError('Refusing to export a non-amd64 Linux image')
    run(['docker','save','--output',str(output/ARCHIVE),IMAGE])
    shutil.copyfile(ROOT/'docs/Fundus_AI_Windows_11_Deployment_Guide.docx',output/'Fundus_AI_Windows_11_Deployment_Guide.docx')
    (output/'samples').mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'samples/FOJ-1000_L.jpg',output/'samples/FOJ-1000_L.jpg')
    manifest = {'release':'20261129','image':IMAGE,'image_id':info['Id'],'platform':'linux/amd64',
                'image_archive':ARCHIVE,'archive_sha256':sha256(output/ARCHIVE),
                'checkpoints_embedded':{name:sha256(ROOT/name) for name in MODELS},
                'authentication_default':False,'customer_port':8056,
                'source_files_sha256':{str(path.relative_to(ROOT)):sha256(path) for path in
                    sorted((ROOT/'fundus_api').rglob('*')) if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py','.html')},
                'validation':'Supplier-only validation record stored outside the customer package.', 'launch_method':'docker run'}
    (internal/'release-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (internal/'image.sha256').write_text(manifest['archive_sha256']+'  '+ARCHIVE+'\n')
    print('Exported customer package:',output,flush=True)
    print('Image:',IMAGE,'platform: linux/amd64',flush=True)
    print('Archive SHA256:',manifest['archive_sha256'],flush=True)

if __name__=='__main__':
    main()
