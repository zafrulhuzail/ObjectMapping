
CREATE TABLE IF NOT EXISTS sr_migrations(version INTEGER PRIMARY KEY, applied_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS sr_objects(
 scene_id TEXT NOT NULL, object_id TEXT NOT NULL, id_scope TEXT NOT NULL,
 accepted_category TEXT, identity_status TEXT NOT NULL DEFAULT 'unknown',
 PRIMARY KEY(scene_id,object_id));
CREATE TABLE IF NOT EXISTS sr_models(
 model_id TEXT PRIMARY KEY, dimension INTEGER NOT NULL, dtype TEXT NOT NULL,
 specification_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sr_evidence(
 evidence_id INTEGER PRIMARY KEY, scene_id TEXT NOT NULL, object_id TEXT NOT NULL,
 evidence_hash TEXT NOT NULL, features_json TEXT NOT NULL, raw_json TEXT NOT NULL,
 created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(scene_id,object_id,evidence_hash),
 FOREIGN KEY(scene_id,object_id) REFERENCES sr_objects(scene_id,object_id));
CREATE TABLE IF NOT EXISTS sr_embeddings(
 embedding_id INTEGER PRIMARY KEY, scene_id TEXT NOT NULL, object_id TEXT NOT NULL,
 model_id TEXT NOT NULL, view_id TEXT NOT NULL, image_sha256 TEXT NOT NULL,
 image_path TEXT NOT NULL, dimension INTEGER NOT NULL, dtype TEXT NOT NULL,
 normalized INTEGER NOT NULL, vector BLOB NOT NULL,
 created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(scene_id,object_id,model_id,view_id),
 FOREIGN KEY(scene_id,object_id) REFERENCES sr_objects(scene_id,object_id),
 FOREIGN KEY(model_id) REFERENCES sr_models(model_id));
CREATE INDEX IF NOT EXISTS sr_embedding_lookup ON sr_embeddings(model_id,scene_id);
