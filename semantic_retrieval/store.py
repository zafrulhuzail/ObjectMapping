"""Versioned SQLite storage. Existing object records and vectors are immutable."""
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np

MIGRATION = (Path(__file__).parent / 'migrations/001_initial.sql').read_text(encoding='utf-8')
MIGRATION_2 = (Path(__file__).parent / 'migrations/002_image_representations.sql').read_text(encoding='utf-8')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def unit_vector(vector, dimension=None):
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError('Embedding must be a nonempty finite vector')
    if dimension is not None and len(array) != dimension:
        raise ValueError('Embedding dimension does not match model')
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        raise ValueError('Zero-length embeddings are invalid')
    return (array / norm).astype('<f4')


def encode_vector(vector, dimension=None):
    return unit_vector(vector, dimension).tobytes()


def decode_vector(blob, dimension, dtype='<f4', normalized=True):
    if dtype != '<f4' or len(blob) != dimension * 4:
        raise ValueError('Corrupt/incompatible embedding dtype or byte length')
    array = np.frombuffer(blob, dtype='<f4').copy()
    if not np.isfinite(array).all() or np.linalg.norm(array) <= 1e-12:
        raise ValueError('Corrupt embedding values')
    if normalized and not np.isclose(np.linalg.norm(array), 1, atol=1e-5):
        raise ValueError('Embedding normalization flag does not match vector')
    return array


class SemanticStore:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute('PRAGMA foreign_keys=ON')
        try:self.migrate()
        except Exception:
            self.connection.close();raise

    def migrate(self):
        exists=self.connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",('sr_migrations',)).fetchone()
        latest=self.connection.execute('SELECT MAX(version) FROM sr_migrations').fetchone()[0] if exists else None
        if latest is not None and latest > 2:
            raise ValueError('Database schema is newer than this module')
        self.connection.executescript('BEGIN;\n'+MIGRATION+'\nINSERT OR IGNORE INTO sr_migrations(version) VALUES (1);\n'+MIGRATION_2+'\nINSERT OR IGNORE INTO sr_migrations(version) VALUES (2);\nCOMMIT;')

    def close(self):
        self.connection.close()

    def put_object(self, scene_id, object_id, id_scope='stable_unity_global_id'):
        if not scene_id or not object_id or id_scope not in {'stable_unity_global_id', 'explicit_stable_id'}:
            raise ValueError('A scene and explicitly stable object ID are required')
        with self.connection:
            self.connection.execute('INSERT OR IGNORE INTO sr_objects(scene_id,object_id,id_scope) VALUES (?,?,?)', (scene_id, object_id, id_scope))
        stored = self.connection.execute('SELECT id_scope FROM sr_objects WHERE scene_id=? AND object_id=?', (scene_id,object_id)).fetchone()
        if stored['id_scope'] != id_scope:
            raise ValueError('Object ID scope differs from existing record')

    def register_model(self, model_id, dimension, specification):
        if not model_id or not isinstance(dimension,int) or dimension < 1:
            raise ValueError('Model ID and positive dimension required')
        specification = canonical(specification)
        row = self.connection.execute('SELECT * FROM sr_models WHERE model_id=?',(model_id,)).fetchone()
        if row and (row['dimension'] != dimension or row['specification_json'] != specification or row['dtype'] != '<f4'):
            raise ValueError('Model ID already registered with different checkpoint or dimensions')
        with self.connection:
            self.connection.execute('INSERT OR IGNORE INTO sr_models VALUES (?,?,?,?)',(model_id,dimension,'<f4',specification))

    def put_evidence(self, scene_id, object_id, features, raw):
        features_text, raw_text = canonical(features), canonical(raw)
        digest = hashlib.sha256((features_text+'\n'+raw_text).encode()).hexdigest()
        with self.connection:
            self.connection.execute('INSERT OR IGNORE INTO sr_evidence(scene_id,object_id,evidence_hash,features_json,raw_json) VALUES (?,?,?,?,?)', (scene_id,object_id,digest,features_text,raw_text))
        return digest

    def put_embedding(self, scene_id, object_id, model_id, view_id, image_sha256, image_path, vector,representation='individual',provenance=None):
        if representation not in {'individual','combined_5view'}:raise ValueError('Unknown image representation')
        model = self.model(model_id)
        blob = encode_vector(vector, model['dimension'])
        row = self.connection.execute('SELECT * FROM sr_embeddings WHERE scene_id=? AND object_id=? AND model_id=? AND view_id=?',(scene_id,object_id,model_id,view_id)).fetchone()
        if row:
            if row['image_sha256'] != image_sha256 or bytes(row['vector']) != blob:
                raise ValueError('Existing view differs. Use an explicit new view/revision ID. Nothing overwritten.')
            recorded=self.connection.execute('SELECT representation,provenance_json FROM sr_image_representations WHERE embedding_id=?',(row['embedding_id'],)).fetchone()
            if (recorded['representation'] if recorded else 'individual')!=representation:raise ValueError('Existing view has a different image representation')
            if recorded and provenance is not None and recorded['provenance_json']!=canonical(provenance):raise ValueError('Existing view provenance differs')
            return False
        with self.connection:
            self.connection.execute('INSERT INTO sr_embeddings(scene_id,object_id,model_id,view_id,image_sha256,image_path,dimension,dtype,normalized,vector) VALUES (?,?,?,?,?,?,?,?,?,?)',
                (scene_id,object_id,model_id,view_id,image_sha256,str(image_path),model['dimension'],'<f4',1,blob))
            eid=self.connection.execute('SELECT last_insert_rowid()').fetchone()[0]
            self.connection.execute('INSERT INTO sr_image_representations VALUES (?,?,?)',(eid,representation,canonical(provenance or {})))
        return True

    def model(self, model_id):
        row = self.connection.execute('SELECT * FROM sr_models WHERE model_id=?',(model_id,)).fetchone()
        if row is None:
            raise ValueError('Model ID is not registered')
        result = dict(row)
        result['specification'] = json.loads(result.pop('specification_json'))
        return result

    def vectors(self, model_id, scene_id=None,representation=None):
        if representation not in {None,'individual','combined_5view'}:raise ValueError('Unknown image representation')
        model = self.model(model_id)
        sql="SELECT e.*,COALESCE(r.representation,'individual') AS representation,r.provenance_json FROM sr_embeddings e LEFT JOIN sr_image_representations r ON r.embedding_id=e.embedding_id WHERE e.model_id=?"
        parameters=[model_id]
        if scene_id is not None:
            sql+=' AND e.scene_id=?';parameters.append(scene_id)
        if representation is not None:
            sql+=" AND COALESCE(r.representation,'individual')=?";parameters.append(representation)
        rows=self.connection.execute(sql+' ORDER BY e.scene_id,e.object_id,e.view_id',parameters).fetchall()
        result=[]
        for row in rows:
            if row['dimension'] != model['dimension']:
                raise ValueError('Stored vector dimension differs from registered model')
            result.append({**dict(row),'vector':decode_vector(row['vector'],row['dimension'],row['dtype'],bool(row['normalized']))})
        return result

    def objects(self, scene_id=None):
        sql='SELECT * FROM sr_objects'
        args=()
        if scene_id is not None:
            sql+=' WHERE scene_id=?';args=(scene_id,)
        return [dict(row) for row in self.connection.execute(sql+' ORDER BY scene_id,object_id',args)]

    def evidence(self, scene_id, object_id):
        row=self.connection.execute('SELECT * FROM sr_evidence WHERE scene_id=? AND object_id=? ORDER BY evidence_id DESC LIMIT 1',(scene_id,object_id)).fetchone()
        if row is None:
            return {'features':{},'raw':{},'evidence_hash':None}
        return {'features':json.loads(row['features_json']),'raw':json.loads(row['raw_json']),'evidence_hash':row['evidence_hash']}

    def fingerprint(self, model_id=None, scene_id=None):
        entries=[]
        for obj in self.objects(scene_id):
            evidence=self.evidence(obj['scene_id'],obj['object_id'])
            entries.append([obj['scene_id'],obj['object_id'],evidence['evidence_hash']])
        if model_id:
            entries.append(self.model(model_id))
            entries.extend([v['scene_id'],v['object_id'],v['view_id'],v['image_sha256'],hashlib.sha256(v['vector'].tobytes()).hexdigest()] for v in self.vectors(model_id,scene_id))
        return hashlib.sha256(canonical(entries).encode()).hexdigest()
