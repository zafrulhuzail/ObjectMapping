"""Run with the existing .venv-geometry interpreter. No model requests."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retrieval.store import SemanticStore
from semantic_retrieval.geometry_enrichment import enrich_geometry

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--scene-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.db.is_file():raise ValueError('Existing indexed database required')
    store=SemanticStore(args.db)
    try:print(json.dumps(enrich_geometry(store,args.scene_id,args.output),indent=2))
    finally:store.close()
