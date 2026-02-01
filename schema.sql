DROP TABLE IF EXISTS feedback;
DROP TABLE IF EXISTS embeddings;

CREATE TABLE feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT,
  text TEXT NOT NULL,
  created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE embeddings (
  feedback_id INTEGER PRIMARY KEY,
  model TEXT NOT NULL,
  vector_json TEXT NOT NULL,
  created_at TEXT DEFAULT (datetime('now')),
  FOREIGN KEY (feedback_id) REFERENCES feedback(id)
);
