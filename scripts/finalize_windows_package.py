#!/usr/bin/env python3
"""Finalize the validated customer ZIP with a minimal three-file customer allowlist."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'release/FundusAI_Windows11_CPU_20261129'
INTERNAL=ROOT/'release/internal'/PACKAGE.name

def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):sha.update(chunk)
    return sha.hexdigest()

def main():
    manifest=json.loads((INTERNAL/'release-manifest.json').read_text())
    assert 'Direct docker run validation: PASSED' in (INTERNAL/'VALIDATION.txt').read_text(), 'Run customer image verification first'
    assert digest(PACKAGE/manifest['image_archive'])==manifest['archive_sha256']
    for relative,expected in manifest['source_files_sha256'].items():
        assert digest(ROOT/relative)==expected,'Application changed after image build: '+relative
    shutil.copyfile(ROOT/'docs/Fundus_AI_Windows_11_Deployment_Guide.docx',PACKAGE/'Fundus_AI_Windows_11_Deployment_Guide.docx')
    paths=['fundus-ai-win11-cpu-amd64.tar','Fundus_AI_Windows_11_Deployment_Guide.docx','samples/FOJ-1000_L.jpg']
    checksums={relative:digest(PACKAGE/relative) for relative in paths}
    (INTERNAL/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n')
    archive=PACKAGE.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as zipped:
        for relative in paths:
            print('Packing:',relative,flush=True)
            zipped.write(PACKAGE/relative,arcname=relative)
    with zipfile.ZipFile(archive) as zipped:
        assert set(zipped.namelist())==set(paths)
        assert zipped.testzip() is None,'ZIP CRC validation failed'
    hash_value=digest(archive)
    (INTERNAL/(archive.name+'.sha256')).write_text(hash_value+'  '+archive.name+'\n')
    print('Delivery ZIP:',archive,flush=True)
    print('Size:',archive.stat().st_size,'bytes',flush=True)
    print('SHA256:',hash_value,flush=True)

if __name__=='__main__':main()
