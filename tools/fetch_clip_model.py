"""Fetch only the existing pinned CLIP files and verify their SHA256 hashes."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest_path=ROOT/'config/clip-model-manifest.json'
    manifest=json.loads(manifest_path.read_text())
    folder=ROOT/'model';folder.mkdir(exist_ok=True)
    for name,record in manifest['files'].items():
        path=folder/name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']:
            print('Verified:',name);continue
        print('Downloading:',name,flush=True)
        temporary=folder/(name+'.part')
        with urllib.request.urlopen(record['source'],timeout=120) as response,temporary.open('wb') as output:
            shutil.copyfileobj(response,output)
        if temporary.stat().st_size!=record['bytes'] or hashlib.sha256(temporary.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Downloaded checkpoint failed verification: '+name)
        temporary.replace(path)
    shutil.copyfile(manifest_path,folder/'model-manifest.json')
    print('Pinned CLIP checkpoint ready.')


if __name__=='__main__':main()
