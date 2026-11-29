# Vector search

graphbuff stores embeddings as ordinary list properties and finds the nearest ones with
a vector index. The Cypher surface is the one Neo4j 5 uses, so existing queries and
drivers work unchanged. The server can also compute the embeddings itself with local
models (`vector.embed`): see [Text embeddings](Embeddings.md).

- [Similarity functions](#similarity-functions)
- [Vector indexes](#vector-indexes)
- [Querying an index](#querying-an-index)
- [Filtered search](#filtered-search)
- [Sparse and multi-vector indexes](#sparse-and-multi-vector-indexes)
- [What gets indexed](#what-gets-indexed)
- [How it works](#how-it-works)
- [Limits](#limits)

## Similarity functions

| Function | Score |
|----------|-------|
| `vector.similarity.cosine(a, b)` | `(1 + cos θ) / 2` |
| `vector.similarity.euclidean(a, b)` | `1 / (1 + d²)`, where `d` is the Euclidean distance |

Both return a FLOAT in [0, 1]; higher is more similar. They work in any query, with or
without an index.

- Arguments are lists of INTEGER or FLOAT of the same length (at least one element).
- `null` for either argument gives `null`; so does cosine with a zero vector.
- Different lengths, non-numbers, NaN or infinity are errors.

```cypher
RETURN vector.similarity.cosine([1, 0], [0, 1]) AS orthogonal,     // 0.5
       vector.similarity.euclidean([0, 0], [3, 4]) AS far          // 1 / 26
```

## Vector indexes

```cypher
CREATE VECTOR INDEX doc_embedding IF NOT EXISTS
FOR (d:Doc) ON d.embedding
OPTIONS {indexConfig: {`vector.dimensions`: 3, `vector.similarity_function`: 'cosine'}}
```

- `FOR ()-[r:TYPE]-() ON r.prop` indexes relationships instead of nodes.
- `vector.dimensions` (1 to 4096) is required. `vector.similarity_function` is `'cosine'`
  (default) or `'euclidean'`. `vector.hnsw.enabled`, `vector.hnsw.m` and
  `vector.hnsw.ef_construction` make the index approximate (see
  [Approximate indexes](#approximate-indexes-hnsw)). `indexProvider` is accepted and
  ignored; any other option is an error.
- `vector.embedding_model: 'name'` records which [embedding model](Embeddings.md) made the
  vectors, so that searches by text (the MCP `search` tool) embed the question with the same
  model. A model of the same dimensions but another kind gives poor results without any
  error, which this prevents. When the server has models, the name must be one of them,
  with the index's dimensions; without models any name is taken. 0.5 and older cannot
  open a store with such an index.
- One property per index. Without a name, the index is called `vector_<Label>_<prop>`.
- A vector index and a range index may sit on the same property.
- `SHOW INDEXES` and `CALL db.indexes()` list it with type `VECTOR` and its options;
  `DROP INDEX name` removes it.
- Index definitions are kept by every storage mode, and creating or dropping one is
  part of its transaction.

## Querying an index

```cypher
CALL db.index.vector.queryNodes('doc_embedding', 10, $embedding)
YIELD node, score
RETURN node.title, score
```

`db.index.vector.queryRelationships(name, k, vector)` yields `relationship, score`.

- Returns at most `k` entities, best score first; equal scores in id order.
- `k` must be at least 1. The query vector must have the index's dimensions (and, for
  cosine, not be all zeros). An unknown index, or a node index queried for
  relationships (or the other way round), is an error.
- Filter after the call with `WHERE`; the filter runs on the `k` results, so ask for
  more than you need when it is selective, or use a [filtered search](#filtered-search).
- Inside a transaction that has written, the query sees those writes.

The results of an index without `vector.hnsw` options are **exact**. When every `Doc` has a
valid embedding, they are the same rows, scores and order as this query, only much faster:

```cypher
MATCH (d:Doc)
RETURN d, vector.similarity.cosine(d.embedding, $embedding) AS score
ORDER BY score DESC, id(d) LIMIT 10
```

## Filtered search

`SEARCH` finds the `k` nearest entities **that match a filter**. It is part of a `MATCH`,
as in Neo4j's Cypher 25. The properties to filter on are declared with the index:

```cypher
CREATE VECTOR INDEX doc_embedding FOR (d:Doc) ON d.embedding
WITH [d.tenant, d.year]
OPTIONS {indexConfig: {`vector.dimensions`: 384}}
```

```cypher
MATCH (d:Doc)
SEARCH d IN (
  VECTOR INDEX doc_embedding
  FOR $embedding
  WHERE d.tenant = 5 AND d.year >= 2024
  LIMIT 10
) SCORE AS score
RETURN d.title, score
```

- **The filter** (the `WHERE` inside) is applied during the search: there are `k` results
  whenever `k` entities match.
  - It compares filter properties with `=`, `<`, `<=`, `>`, `>=` or `IN`, joined by `AND`.
    A boolean property can stand alone: `d.open`, `NOT d.open`.
  - The other side is any expression without the searched variable.
  - Anything else there is an error.
- **The rest of the `MATCH`** (labels, types and properties in the pattern, and its own
  `WHERE`, before or after the `SEARCH`) filters the results, so there can be fewer than `k`.
- **The pattern** is a node, or one relationship, and names only the searched variable,
  which must be new. Only that variable can have labels, types or properties. A
  relationship index is searched with a direction: `MATCH ()-[r:NEAR]->() SEARCH r IN (…)`.
- **The vector, the limit and the filter's values** may use parameters and the variables
  bound before, so one query can search for many vectors. A `null` vector finds nothing.
- `LIMIT` is required. `SCORE AS` is optional; its variable can be used in the `WHERE` of the
  `MATCH`. Results come best first.
- `OPTIONAL MATCH … SEARCH` gives a row of nulls when there are no results.
- `EXPLAIN` and `PROFILE` show it as `VectorSearch`; `PROFILE` also says how the results were
  found: `by HNSW graph`, `by matching vectors` (each that passes the filter was scored),
  `by all vectors`, or `by scan of the store` (inside a transaction).

**Filter properties** can be numbers, strings, booleans and temporal values. Anything else
counts as `null`, and so does a missing property: the entity is still indexed, but passes no
condition on it. There can be up to 15. Their values are kept in memory next to the vectors
(4 bytes per entity and property, plus each distinct value) and follow every commit.
`SHOW INDEXES` lists them after the vector property. To change them, drop the index and
create it again.

**How it runs.** The filter is tested once per distinct value, which tells exactly which
entities match. An exact index scores just those when they are few, and otherwise all
vectors, as without a filter. An HNSW index searches its graph, where entities that do not
match only lead the search on, or scores the ones that match when that takes less work.
Scores are exact in every case, and so are the results, except when an HNSW graph is searched.

100,000 clustered 128-dimension vectors, 10 nearest, by the share that passes the filter
(4 CPU threads, an RX 5700 XT; `vecbench`):

| Share | `MATCH … WHERE … ORDER BY` | exact, CPU | exact, GPU | HNSW |
|------:|------:|------:|------:|------:|
| 1 % | 58 ms | 0.34 ms | 0.33 ms | 0.34 ms |
| 10 % | 140 ms | 2.3 ms | 2.4 ms | 2.3 ms |
| 50 % | 540 ms | 6.3 ms | 2.5 ms | 1.8 ms |
| 100 % | 890 ms | 6.7 ms | 3.0 ms | 1.1 ms |

HNSW found all of the true 10 nearest in every case.

A store with an index that has filter properties cannot be opened by graphbuff 0.5 or older.

## Approximate indexes (HNSW)

An exact index scores every vector, so its queries slow down linearly as the index grows.
An approximate index searches a graph of the vectors (HNSW, as Neo4j's vector indexes do)
and looks at a small part of them:

```cypher
CREATE VECTOR INDEX doc_embedding FOR (d:Doc) ON d.embedding
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.hnsw.enabled`: true}}
```

- `vector.hnsw.m` (2 to 512, default 16): neighbours each vector keeps in the graph (twice
  that on the bottom layer). More gives better recall and a slower build.
- `vector.hnsw.ef_construction` (1 to 3200, default 100): candidates each insertion
  considers. More gives a better graph and a slower build.
- Giving `m` or `ef_construction` turns HNSW on; `vector.hnsw.enabled: false` with either
  is an error. `SHOW INDEXES` lists all three.
- A query takes the best `max(4 × k, 200)` candidates the graph search finds and scores
  them exactly from the stored property, so every score is the exact score and the order
  is exact among the results. A true neighbour the search misses can be absent: on
  clustered 128-dimension vectors (100,000 of them), recall@10 is 0.99, at about 0.9 ms
  per query against 12 ms for the exact index.
- The graph is built in memory on the index's first query (about 5 seconds for those
  100,000 vectors, on one core; uniformly random vectors, the worst case, take several
  times longer), and saved to a file in the database's directory (below). Commits keep it current: a changed vector is
  inserted anew and its old node is marked deleted; once deleted nodes outnumber live
  ones, the graph is built again.
- Inside an explicit transaction, the index is searched exactly, as the transaction sees
  the data.
- **After a restart** of a hybrid or persistent database, the first query loads the saved
  graph instead of building it: for 100,000 clustered 128-dimension vectors, 0.6 s (hybrid)
  or 1 s (persistent) instead of 17 s, from a file of 8.5 MiB (`hnsw-<hash>.graph`).
  - The file holds the links of the graph, not the vectors, which are read from the store.
    Vectors that are not as they were when it was saved are taken out of the graph or put
    into it, so a crash, or a backup in the place of the store, does not matter. If more
    than one in eight of its vectors are not, or the file is damaged, the graph is built.
  - It is saved when it was built, by the query that finds a tenth of it changed, at a
    checkpoint and when the database is closed. Graphs of fewer than 1,000 vectors are not.
  - The file can be deleted at any time (with the database closed). Backups do not have it.
- Memory: the vectors as for an exact index, plus about `2 × m` links of 4 bytes per vector.

## Sparse and multi-vector indexes

bge-m3's other two outputs, lexical weights (`vector.embedSparse`) and a vector per token
(`vector.embedMulti`, ColBERT), have indexes of their own (see
[Lexical weights and ColBERT](Embeddings.md#lexical-weights-and-colbert-bge-m3)). They are
vector indexes with `vector.type` `'sparse'` or `'multi'` (`'dense'`, the default, is the
index above), searched with the same procedures and `SEARCH`:

```cypher
// Lexical weights, stored as two lists (a property holds no map).
CREATE VECTOR INDEX doc_lexical FOR (d:Doc) ON (d.lexTokens, d.lexWeights)
OPTIONS {indexConfig: {`vector.type`: 'sparse'}};

// ColBERT vectors, stored one after another in one flat list.
CREATE VECTOR INDEX doc_colbert FOR (d:Doc) ON d.colbert
OPTIONS {indexConfig: {`vector.type`: 'multi', `vector.dimensions`: 1024}};

WITH vector.embedSparse($question, 'bge-m3') AS w
CALL db.index.vector.queryNodes('doc_lexical', 10, w) YIELD node, score
RETURN node.title, score;

MATCH (d:Doc)
SEARCH d IN (VECTOR INDEX doc_colbert FOR vector.embedMulti($question, 'bge-m3') WHERE d.year >= 2024 LIMIT 10)
SCORE AS score
RETURN d.title, score;
```

**Sparse** (`ON (n.tokens, n.weights)`: exactly those two properties, in that order):

- Searched with a map of token to weight, as `vector.embedSparse` makes it. Finds the
  entities that share a token with it, neither weight 0, scored as
  `vector.sparseScore(query, n.tokens, n.weights)`. The results are **exact**: the same rows,
  scores and order as `MATCH … WHERE <shares a token> ORDER BY score DESC, id(n) LIMIT k`.
- Indexed: two lists of the same length, of strings and of finite numbers, with a weight
  that is not 0. A token repeated takes its last weight, as `vector.sparseScore` reads it.
- It is an inverted index: for each token, the entities that have it and its weight there
  (8 bytes each, plus each distinct token). A query reads only the lists of its own tokens.
- Takes no `vector.dimensions`, `vector.similarity_function` or `vector.hnsw.*`.

**Multi-vector** (`ON n.p`, with `vector.dimensions`, the dimensions of each vector):

- Searched with a list of vectors of those dimensions, as `vector.embedMulti` makes it (or
  all of them in one flat list). Scored as `vector.maxSim(query, n.p)`: for each query
  vector its best dot product with one of the entity's, averaged.
- Indexed: a non-empty list of finite numbers whose length is a multiple of the dimensions.
- Exact by default: every token vector is scored against every query vector (on the GPU
  with `queries.gpu = true`), and the results are the same as
  `ORDER BY vector.maxSim(query, n.p) DESC, id(n) LIMIT k`. Memory: 4 bytes × dimensions ×
  all token vectors (bge-m3: 4 KiB per token).
- `vector.hnsw.*` makes it approximate: a graph of all token vectors finds the
  `max(4 × k, 200)` nearest of each query vector, and the entities they belong to are
  scored (exactly). An entity whose vectors are each a little less near can be missed. The
  graph is built on the first query, kept current by commits, and saved to a file as the
  graph of a dense HNSW index is ([after a restart](#approximate-indexes-hnsw), same rules:
  `hnsw-<hash>.graph`, graphs of fewer than 1,000 token vectors are not saved). An entity
  whose vectors are not all in the file as they are in the store has its vectors inserted
  anew; a file that is damaged, of another index, or out of date by more than one in eight
  of its vectors is ignored and the graph built.
- Takes no `vector.similarity_function`: MaxSim compares by dot products (bge-m3's vectors
  have unit length, so they are cosines).

**Both:**

- `WITH [n.a, …]` filter properties and `SEARCH … WHERE` work as for dense indexes. So does
  `vector.embedding_model`; when the server has models, that model must have the output
  (`sparse` or `multi_vector` in its `model.toml`) and, for multi-vector, the dimensions.
- A dense, a sparse and a multi-vector index may sit on the same property, but not two of
  one type.
- `SHOW INDEXES` lists them with type `VECTOR` and `vector.type` in their options.
  `PROFILE` shows how a search ran: `by inverted index` (sparse), `by all vectors`,
  `by matching vectors` (only the entities that pass the filter, when they are few),
  `by HNSW graph`, or `by scan of the store` (inside a transaction).
- The MCP `search` tool uses dense indexes only.
- 0.6 and older cannot open a store with either.

## What gets indexed

This and the next section are about dense indexes; sparse and multi-vector ones are
[above](#sparse-and-multi-vector-indexes).

Nodes with the label (or relationships of the type) whose property is a list of exactly
`vector.dimensions` finite numbers; for cosine, not all zeros. Anything else, such as a
missing property, a string or a list of the wrong length, is skipped silently: writes
never fail because of a vector index. Set vectors with plain `SET`:

```cypher
MATCH (d:Doc {id: $id}) SET d.embedding = $embedding
```

## How it works

This is how an exact index works; for HNSW, see above.

- The index keeps each indexed vector as one row of 32-bit floats in memory (normalized
  for cosine), built from the committed data on its first query.
- Each commit updates only the rows of the entities it changed, so the index stays
  current without rebuilding.
- A query scores every row (multithreaded on the CPU, or on the GPU with
  `queries.gpu = true` and the `gpu` build), then re-scores the candidates near the
  k-th score from the stored property in 64-bit floats. That keeps the results exact
  despite the 32-bit copy.
- Memory: 4 bytes × dimensions × indexed entities (1 million 768-dimension vectors take
  about 3 GiB).

## Limits

- An exact search scores all vectors, so its cost grows linearly with their number; an
  HNSW index does not, but is approximate. There is no quantization.
- The filter of a `SEARCH` has no `OR`, `<>`, `IS NULL` or string predicates.
- The in-memory rows of exact indexes are built again after a restart, on each index's
  first query. The HNSW build runs on one core.
- Building a relationship vector index scans all relationships.
- The Neo4j 2025 `VECTOR` value type, vector indexes on several labels, and `SEARCH` on
  full-text indexes are not supported.
- A multi-vector index has no token pruning or compression of its vectors (as PLAID has):
  it keeps every token vector.
