"""Build local absolute paths from an immutable portable database snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parents[1]


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def prepare_data(folder):
    folder=Path(folder).resolve()
    source=folder/'portable.sqlite3';target=folder/'objects.sqlite3';stamp=folder/'local-paths.json'
    if not source.is_file():
        if target.is_file():return target
        raise ValueError('Office data is missing. Extract the private transfer package into this repository first.')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest=json.loads((folder/'portable-manifest.json').read_text(encoding='utf-8'))
    if manifest['portable_database_sha256']!=digest:raise ValueError('Portable database hash differs from its manifest')
    current={'data_folder':str(folder),'portable_sha256':digest}
    if target.is_file() and stamp.is_file() and json.loads(stamp.read_text())==current:return target
    def paths(value):
        if isinstance(value,dict):return {k:paths(v) for k,v in value.items()}
        if isinstance(value,list):return [paths(v) for v in value]
        if isinstance(value,str) and value.startswith('@DATA@/'):
            path=(folder/value[len('@DATA@/'):]).resolve()
            if not path.is_relative_to(folder) or not path.is_file():raise ValueError('Missing or unsafe portable asset: '+value)
            return str(path)
        return value
    temporary=folder/'objects.building.sqlite3'
    if temporary.exists():raise ValueError('An unfinished data build exists. Close all searches and inspect '+str(temporary))
    original=sqlite3.connect(source);db=sqlite3.connect(temporary)
    try:
        original.backup(db)
        for eid,features,raw in db.execute('SELECT evidence_id,features_json,raw_json FROM sr_evidence').fetchall():
            f=canonical(paths(json.loads(features)));r=canonical(paths(json.loads(raw)))
            evidence_hash=hashlib.sha256((f+'\n'+r).encode()).hexdigest()
            db.execute('UPDATE sr_evidence SET features_json=?,raw_json=?,evidence_hash=? WHERE evidence_id=?',(f,r,evidence_hash,eid))
        for eid,path in db.execute('SELECT embedding_id,image_path FROM sr_embeddings').fetchall():
            db.execute('UPDATE sr_embeddings SET image_path=? WHERE embedding_id=?',(paths(path),eid))
        db.commit()
        if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Local database integrity check failed')
    finally:
        db.close();original.close()
    temporary.replace(target)
    stamp.write_text(json.dumps(current,indent=2),encoding='utf-8')
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-folder',type=Path,default=ROOT/'data/office')
    args=parser.parse_args()
    print('Local database ready:',prepare_data(args.data_folder))
