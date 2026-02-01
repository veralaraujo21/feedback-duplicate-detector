export interface Env {
  DB: D1Database;
  AI: Ai; // Workers AI binding (run embedding + text models)
}

type IngestItem = {
  source?: string;
  text: string;
};

const EMBEDDING_MODEL = "@cf/baai/bge-small-en-v1.5";
const LABEL_MODEL = "@cf/meta/llama-3.1-8b-instruct";
const SIMILARITY_THRESHOLD = 0.85;
const BACKFILL_LIMIT = 50;

interface EmbeddingResponse {
  data: number[][];
  shape?: number[];
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    // Simple health check
    if (request.method === "GET" && url.pathname === "/") {
      return new Response(
        "OK — Duplicate Detector API is running. POST /ingest, POST /backfill-embeddings, GET /clusters",
        { status: 200 }
      );
    }

    // POST /ingest — store feedback + generate embeddings
    if (request.method === "POST" && url.pathname === "/ingest") {
      let body: unknown;
      try {
        body = await request.json();
      } catch {
        return json({ error: "Invalid JSON body" }, 400);
      }

      const items = (body as any)?.items;
      if (!Array.isArray(items) || items.length === 0) {
        return json({ error: "Body must include a non-empty 'items' array" }, 400);
      }

      const inserted: Array<{ id: number; source: string | null; text: string }> = [];
      const texts: string[] = [];

      for (const raw of items) {
        const text = typeof raw?.text === "string" ? raw.text.trim() : "";
        const source =
          typeof raw?.source === "string" && raw.source.trim() !== ""
            ? raw.source.trim()
            : null;

        if (!text) {
          return json({ error: "Each item must have a non-empty 'text' field" }, 400);
        }

        const result = await env.DB.prepare(
          "INSERT INTO feedback (source, text) VALUES (?, ?)"
        )
          .bind(source, text)
          .run();

        const id = Number((result as any)?.meta?.last_row_id);
        inserted.push({ id, source, text });
        texts.push(text);
      }

      // Batch-generate embeddings for all inserted items
      try {
        const embResp = (await env.AI.run(EMBEDDING_MODEL, {
          text: texts,
        })) as EmbeddingResponse;

        if (embResp?.data?.length === inserted.length) {
          for (let i = 0; i < inserted.length; i++) {
            await env.DB.prepare(
              "INSERT INTO embeddings (feedback_id, model, vector_json) VALUES (?, ?, ?)"
            )
              .bind(inserted[i].id, EMBEDDING_MODEL, JSON.stringify(embResp.data[i]))
              .run();
          }
        }
      } catch (e) {
        // Embedding failed — still return inserted, log for friction
        console.warn("Embedding generation failed:", e);
      }

      return json({ inserted_count: inserted.length, inserted }, 200);
    }

    // POST /backfill-embeddings — generate embeddings for feedback that doesn't have any yet
    if (request.method === "POST" && url.pathname === "/backfill-embeddings") {
      const rows = await env.DB.prepare(
        `SELECT f.id, f.text
         FROM feedback f
         LEFT JOIN embeddings e ON f.id = e.feedback_id
         WHERE e.feedback_id IS NULL
         ORDER BY f.id
         LIMIT ?`
      )
        .bind(BACKFILL_LIMIT)
        .all<{ id: number; text: string }>();

      const missing = (rows.results ?? []) as { id: number; text: string }[];

      if (missing.length === 0) {
        return json({ backfilled: 0, message: "No feedback without embeddings." });
      }

      const texts = missing.map((it) => it.text);

      try {
        const embResp = (await env.AI.run(EMBEDDING_MODEL, {
          text: texts,
        })) as EmbeddingResponse;

        if (embResp?.data?.length === missing.length) {
          for (let i = 0; i < missing.length; i++) {
            await env.DB.prepare(
              "INSERT INTO embeddings (feedback_id, model, vector_json) VALUES (?, ?, ?)"
            )
              .bind(missing[i].id, EMBEDDING_MODEL, JSON.stringify(embResp.data[i]))
              .run();
          }
        }
      } catch (e) {
        return json({
          backfilled: 0,
          error: "Embedding generation failed",
          details: String(e),
        }, 500);
      }

      return json({ backfilled: missing.length });
    }

    // GET /clusters — detect duplicates by clustering similar feedback
    if (request.method === "GET" && url.pathname === "/clusters") {
      const withLabels = url.searchParams.get("labels") !== "false";

      const rows = await env.DB.prepare(
        `SELECT f.id, f.source, f.text, e.vector_json
         FROM feedback f
         INNER JOIN embeddings e ON f.id = e.feedback_id
         ORDER BY f.id`
      ).all<{
        id: number;
        source: string | null;
        text: string;
        vector_json: string;
      }>();

      const items = (rows.results ?? []) as {
        id: number;
        source: string | null;
        text: string;
        vector_json: string;
      }[];

      if (items.length === 0) {
        return json({
          total_feedback: 0,
          clusters: [],
          message: "No feedback with embeddings. Use POST /ingest first.",
        });
      }

      const vectors = items.map((it) => JSON.parse(it.vector_json) as number[]);
      const clusters = clusterBySimilarity(items, vectors, SIMILARITY_THRESHOLD);

      const clusterResults = clusters.map((cluster) => ({
        count: cluster.length,
        items: cluster.map((it) => ({
          id: it.id,
          source: it.source,
          text: it.text,
        })),
        examples: cluster.slice(0, 3).map((it) => it.text),
        label: null as string | null,
      }));

      if (withLabels && env.AI) {
        for (let i = 0; i < clusterResults.length; i++) {
          const examples = clusterResults[i].examples.join("; ");
          try {
            const labelResp = (await env.AI.run(LABEL_MODEL, {
              prompt: `Summarize this product feedback in 5 words or less: "${examples}"`,
              max_tokens: 20,
            })) as { response?: string };
            clusterResults[i].label =
              labelResp?.response?.trim().replace(/^["']|["']$/g, "") ?? null;
          } catch {
            clusterResults[i].label = null;
          }
        }
      }

      return json({
        total_feedback: items.length,
        cluster_count: clusterResults.length,
        clusters: clusterResults,
      });
    }

    return json({ error: "Not found" }, 404);
  },
};

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  let dot = 0,
    normA = 0,
    normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

function clusterBySimilarity<T>(
  items: T[],
  vectors: number[][],
  threshold: number
): T[][] {
  const n = items.length;
  const parent = Array.from({ length: n }, (_, i) => i);

  function find(i: number): number {
    if (parent[i] !== i) parent[i] = find(parent[i]);
    return parent[i];
  }

  function union(i: number, j: number) {
    parent[find(i)] = find(j);
  }

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (cosineSimilarity(vectors[i], vectors[j]) >= threshold) {
        union(i, j);
      }
    }
  }

  const groups = new Map<number, T[]>();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root)!.push(items[i]);
  }

  return Array.from(groups.values());
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}
