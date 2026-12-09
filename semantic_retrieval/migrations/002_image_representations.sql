CREATE TABLE IF NOT EXISTS sr_image_representations(
 embedding_id INTEGER PRIMARY KEY,
 representation TEXT NOT NULL CHECK(representation IN ('individual','combined_5view')),
 provenance_json TEXT NOT NULL,
 FOREIGN KEY(embedding_id) REFERENCES sr_embeddings(embedding_id));
CREATE INDEX IF NOT EXISTS sr_representation_lookup ON sr_image_representations(representation);
