# Supported Cypher

**openCypher TCK:** all 3,896 scenarios in the openCypher TCK 2024.3 pass (100 %).
The TCK is the official compatibility suite for openCypher. The TCK
checks errors only by category, not by detail code. The suite and the full table per
feature are in [`integration-tests/tck`](../integration-tests/tck/README.md).

* **Clauses:** `MATCH`, `OPTIONAL MATCH`, `WHERE`, `CREATE`, `MERGE` (+ `ON CREATE SET` / `ON MATCH SET`),
  `SET` (`n.p = v`, `n = {…}`, `n += {…}`, `n:Label`), `REMOVE`, `DELETE`, `DETACH DELETE`,
  `UNWIND`, `WITH`, `RETURN`, `DISTINCT`, `ORDER BY`, `SKIP`, `LIMIT`, `UNION [ALL]`,
  `FOREACH (x IN list | updates)`,
  `LOAD CSV [WITH HEADERS] FROM 'file:///data.csv' AS row [FIELDTERMINATOR ';']` (files inside
  the import directory: `Database::set_import_dir` / `DatabaseManager::set_import_dir`,
  `storage.import_dir` for the server, the current directory by default in the CLI; `http://`
  and `https://` URLs that start with an allowed prefix: `storage.load_csv_urls` for the
  server, `set_csv_urls` with your own opener when embedded; gzip files such as `data.csv.gz`
  are decompressed as they are read; each record is a list of strings, or a map by header; an
  unquoted empty field is `null`, `""` an empty string),
  `CALL { … }` subqueries (run once per row; import outer variables with `CALL (a, b) { … }`,
  `CALL (*) { … }` or a leading `WITH a, b`; they may change the graph, and a subquery without
  `RETURN` keeps each row once)
* **Batched updates:** `CALL { … } IN [n] [CONCURRENT] TRANSACTIONS [OF n ROWS] [ON ERROR
  CONTINUE | BREAK | FAIL] [REPORT STATUS AS s]` runs the subquery in batches of input rows
  (1000 by default), each in a transaction of its own that commits before the next starts and
  sees the ones before it, so one query can load or delete more than one transaction should
  hold:

  ```cypher
  LOAD CSV WITH HEADERS FROM 'file:///people.csv' AS row
  CALL (row) { CREATE (:Person {id: toInteger(row.id), name: row.name}) } IN TRANSACTIONS OF 10000 ROWS

  MATCH (n:Old) CALL (n) { DETACH DELETE n } IN TRANSACTIONS
  ```

  The input rows are read from the state the query started on, a batch at a time. When a batch
  fails, `ON ERROR FAIL` (the default) stops with the error, keeping the batches committed
  before; `CONTINUE` goes on with the next batch, and `BREAK` runs no more. With `CONTINUE` or
  `BREAK`, the rows of a batch that did not commit go on with `null` for what the subquery
  returns, and `REPORT STATUS AS s` adds to every row a map `s` with `started`, `committed`,
  `transactionId` and `errorMessage`. A timeout or cancellation stops the query, keeping the
  committed batches. Statistics add up all committed batches. It runs only as a query of its
  own, not in an explicit transaction, and the clauses before and after it may only read.
  Batches run one at a time (`CONCURRENT` is accepted). One per query, not in a `UNION`, not
  nested in a subquery; no `PROFILE`, no `ON ERROR RETRY`.
* **Procedures:** `CALL db.labels() YIELD label AS l WHERE l STARTS WITH 'P'`, anywhere in a
  query (one call per row; `YIELD` is required there). A query that is only a `CALL` returns
  every output, and may leave out `YIELD` and the parentheses (`CALL db.labels`; arguments then
  come from the parameters of the same names). Built in: `db.labels()`,
  `db.relationshipTypes()`, `db.propertyKeys()`, the schema procedures (below), `db.indexes()`, `db.constraints()`,
  `db.awaitIndexes()`, `dbms.procedures()`, `dbms.functions()`, `dbms.components()`, the
  vector and full-text index procedures (`db.index.vector.*`, `db.index.fulltext.*`), the
  embedding procedures `vector.embedBatch(texts, model?, options?)`, `vector.chunk(text, model?, options?)`, `vector.embedChunks(text, model?, options?)` and `vector.models()`
  ([Text embeddings](Embeddings.md)), and
  the writing `db.create.setNodeVectorProperty(node, key, vector)` and
  `db.create.setRelationshipVectorProperty(relationship, key, vector)` (the vector checked:
  1 to 4096 finite numbers, stored as floats), and `ts.append(entity, key, points, options?)` and
  `ts.deleteRange(entity, key, from, to, options?)`
  ([Changing stored time series](#changing-stored-time-series)), and `ts.createRollup`, `ts.dropRollup`
  and the reading `ts.rollups` ([Rollups](#rollups)); `SHOW PROCEDURES` lists them, with their
  `mode` (`READ` or `WRITE`). A query that calls a write procedure is a writing query (it
  needs the editor role), and may end with a call to a `VOID` procedure. `OPTIONAL CALL proc(…) YIELD …` and `OPTIONAL CALL { … }` keep
  an input row the call returns nothing for, with the new variables null (no `YIELD … WHERE`
  after `OPTIONAL CALL`: filter in a `WITH … WHERE`).
* **Schema:** `db.schema.nodeTypeProperties()` (nodeType, nodeLabels, propertyName,
  propertyTypes, mandatory: per combination of labels) and `db.schema.relTypeProperties()`
  (relType, propertyName, propertyTypes, mandatory) give the properties and their types
  (Neo4j's names: `String`, `Long`, `Double`, `DoubleArray`, `Date`, …; `mandatory` when every
  node or relationship has it). `db.schema.visualization()` gives `nodes` (maps of a label's
  `name` and `count`) and `relationships` (maps of `type`, `start` and `end` labels: which
  types connect which labels); unlike Neo4j's, they are maps, not virtual nodes. They learn
  from the first 1000 nodes per label and relationships per type; pass
  `{sampleSize: n}` (or `-1` for all) to change that.
* **Introspection:** `SHOW [ALL | BUILT IN | USER DEFINED] FUNCTIONS` lists the built-in
  functions (name, category, signature, description, aggregating, isBuiltIn; filter with
  `CALL dbms.functions() YIELD … WHERE …`). On `graphbuff-server`, `SHOW SETTINGS [names]
  [YIELD … | WHERE …]` lists the config file's settings for administrators (name, value,
  isDynamic, defaultValue, description; the token's value is hidden).
  Applications add procedures in Rust with `Database::register_procedure` (or
  `DatabaseManager::register_procedure` for every database):

  ```rust
  use graphbuff::{ProcedureSignature, ProcedureType, Value};
  db.register_procedure(
      ProcedureSignature::new("my.range", ["n"], ["i"])
          .input_types([ProcedureType::Integer])
          .description("0 .. n-1"),
      |_ctx, args| {
          let n = match args[0] { Value::Int(n) => n, _ => 0 };
          Ok((0..n).map(|i| vec![Value::Int(i)]).collect())
      },
  )?;
  ```

  Parameters are `ANY` unless given types (`input_types`); an argument of another type
  fails the call, at compile time when it is a literal (`null` fits every type, an integer
  fits `FLOAT` and `NUMBER`). A procedure registered with `.writes()` may change the graph
  through its context (`ctx.set_property(&node, key, value)`, `ctx.add_label`,
  `ctx.remove_label`); the changes are made when the call returns, so the call for the next
  row sees them and the call itself does not. A read procedure that tries fails the query.
* **Schema:** `CREATE [RANGE] INDEX [name] [IF NOT EXISTS] FOR (n:L) ON (n.p [, n.q …])`,
  `… FOR ()-[r:T]-() ON (r.p [, r.q …])` (relationship indexes), `CREATE INDEX ON :L(p [, q …])`,
  `DROP INDEX name [IF EXISTS]`, `DROP INDEX ON :L(p [, q …])`, `SHOW INDEXES` (name, entity
  type, label or type, properties, `RANGE`, `VECTOR`, `FULLTEXT`, `POINT`, `TEXT` or `LOOKUP`,
  options), vector indexes (see *Vectors* below), full-text indexes (see *Full-text* below),
  point indexes (see *Spatial values* below), text indexes `CREATE TEXT INDEX [name] [IF NOT
  EXISTS] FOR (n:L) ON (n.p)` (or `FOR ()-[r:T]-() ON (r.p)`; one property; `MATCH` seeks them
  for `n.p STARTS WITH s`, `ENDS WITH s` and `CONTAINS s`, where a range index answers only
  `STARTS WITH`), lookup indexes `CREATE LOOKUP INDEX [name] [IF NOT EXISTS] FOR (n) ON EACH
  labels(n)` and `FOR ()-[r]-() ON [EACH] type(r)` (one of each; listed with null labels and
  properties, and accepted for compatibility: label and type scans need none), `CREATE CONSTRAINT [name] [IF NOT EXISTS] FOR (n:L) REQUIRE n.p IS UNIQUE` (also `IS NOT NULL`,
  `(n.a, n.b) IS UNIQUE | NODE KEY`, and property types `n.p IS :: INTEGER | FLOAT`
  (`IS TYPED`, `LIST<STRING NOT NULL>`); the older `ON … ASSERT …` form works too), the same
  on relationships `FOR ()-[r:T]-() REQUIRE r.p IS UNIQUE | NOT NULL | :: <type>` and
  `(r.a, r.b) IS RELATIONSHIP KEY`, `DROP CONSTRAINT name [IF EXISTS]`, `SHOW CONSTRAINTS`
  (name, type, label or type, properties, entity type, property type)
* **Databases** (through a `Session`): `CREATE [OR REPLACE] DATABASE name [IF NOT EXISTS] [OPTIONS {…}]`,
  `DROP DATABASE name [IF EXISTS] [DUMP DATA]`, `ALTER DATABASE name SET ACCESS READ ONLY | READ WRITE`,
  `ALTER DATABASE name SET OPTION key value` (converts the storage; [Databases](Databases.md#changing-the-storage)),
  `SHOW DATABASES`, `SHOW DATABASE name`, `SHOW DEFAULT DATABASE`, `USE name`, `USE name <query>`,
  `CREATE [OR REPLACE] ALIAS a FOR DATABASE db`, `ALTER ALIAS a SET DATABASE TARGET db`,
  `DROP ALIAS a FOR DATABASE`, `SHOW ALIASES FOR DATABASES` ([Databases](Databases.md))
* **Patterns:** labels, label expressions on nodes (`(n:A|B)`, `(n:A&B)`, `(n:A&!B)`, `(n:%)` for
  any label, `(n:!%)` for none, parentheses) and relationships (`[:A|B]`, `[:!A]`, `[:%]`; `[:A&B]`
  matches nothing), also in `WHERE n:A|B` and `WHERE r:T` (a relationship's type is its label;
  in a list comprehension's `WHERE`, write `(x:A|B)` since `|` starts the mapping),
  inline property maps, `$param` maps, directions `-->` `<--` `--`, variable length `*`, `*n`, `*min..max`, named paths `p = (…)`, pattern predicates in `WHERE`,
  `shortestPath((a)-[:T*]->(b))` and `allShortestPaths(…)` (a bidirectional breadth-first search;
  `WHERE` conditions on the path or its relationships are applied during the search, so the result
  is the shortest path that passes them)
* **Expressions:** integer literals in decimal, hexadecimal (`0x1F`) and octal (`0o17`), floats
  with or without integer digits (`.5`, `1e-3`), arithmetic, string concatenation, comparison chains, three-valued `AND/OR/XOR/NOT`,
  `IN`, `STARTS WITH`, `ENDS WITH`, `CONTAINS`, `=~` (Java-style regular expressions, whole-string
  match, flags such as `(?i)`; no lookaround or backreferences; without `m`, `$` matches only at the very end), `IS [NOT] NULL`, `IS [NOT] [NFC|NFD|NFKC|NFKD] NORMALIZED`, indexing and slicing, maps, lists,
  `CASE`, list comprehensions, pattern comprehensions (`[(a)-[:KNOWS]->(b) WHERE b.age > 30 | b.name]`,
  also with a named path), map projections (`n {.name, .*, age: n.born + 1, other}` on nodes,
  relationships and maps; `null` stays `null`), `reduce(acc = init, x IN list | expr)`, `all/any/none/single`, parameters, `EXISTS { … }`, `COUNT { … }` and
  `COLLECT { … }` subqueries (a pattern with an optional `WHERE`, or a full read-only query; they
  see every outer variable)
* **Aggregates:** `count`, `count(*)`, `sum`, `avg`, `min`, `max`, `collect`, `stdev`, `stdevp`,
  `percentileCont`, `percentileDisc`, [`ts.collect`](#time-series-from-rows), [`ts.sumAll`, `ts.avgAll`, `ts.mergeAll`](#combining-the-time-series-of-many-rows) (with `DISTINCT`), implicit grouping by the items without
  aggregates. Next to an aggregate, only grouping keys, their properties, literals and
  parameters may appear (`RETURN me.age + count(*)` without `me` as a key is an error, as in
  Neo4j); a map projection groups by its own variable (`RETURN p {.name, friends:
  collect(f.name)}` gives a row per `p`)
* **Functions:** `id`, `elementId`, `labels`, `type`, `keys`, `properties`, `startNode`, `endNode`, `nodes`,
  `relationships`, `length`, `size`, `degree`, `head`, `last`, `tail`, `range`, `reverse`, `coalesce`, `isEmpty`,
  `toUpper` / `upper`, `toLower` / `lower`, `trim` / `btrim`, `ltrim`, `rtrim` (each with an optional
  string of characters to trim), `replace`, `substring`, `left`, `right`, `split`, `char_length`,
  `character_length`, `normalize(s [, NFC|NFD|NFKC|NFKD])` (Unicode 18.0), `toString`, `toStringOrNull`, `toInteger`, `toFloat`, `toBoolean` (and their
  `…OrNull` forms), `toIntegerList`, `toFloatList`, `toBooleanList`, `toStringList`, `nullIf`,
  `valueType`, `randomUUID`, `abs`, `sign`, `ceil`, `floor`, `round` (also
  `round(x, precision[, mode])` with `UP`, `DOWN`, `CEILING`, `FLOOR`, `HALF_UP` (default),
  `HALF_DOWN`, `HALF_EVEN`, rounding the number as written: `round(2.675, 2)` is `2.68`), `sqrt`,
  `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `cot`, `asin`, `acos`, `atan`, `atan2`, `haversin`,
  `degrees`, `radians`, `isNaN`, `pi`, `e`, `rand`, `timestamp`, `exists`
* **`apoc`-style basics,** built in (no plugin): `apoc.coll.sum`, `apoc.coll.avg`, `apoc.coll.min`,
  `apoc.coll.max`, `apoc.coll.toSet`, `apoc.coll.sort`, `apoc.coll.flatten` (`true` for deep),
  `apoc.coll.contains`, `apoc.coll.indexOf`, `apoc.text.join`, `apoc.map.merge`,
  `apoc.map.fromPairs`. Other `apoc.*` names return `Unsupported`
* **Temporal values:** `date`, `localtime`, `time`, `localdatetime`, `datetime` and `duration`,
  built from ISO 8601 strings (`date('2015-07-21')`, `datetime('2015-07-21T21:40:32.142+01:00')`,
  `duration('P1Y2M10DT2H30M')`), from maps (`date({year: 2015, week: 30, dayOfWeek: 2})`,
  `datetime({date: d, hour: 10, timezone: '+02:00'})`, `duration({hours: 1.5})`), from each other
  (`date(dt)`), or with no argument for the current time (one clock per statement; also
  `date.statement()` and friends). Fields such as `d.year`, `d.week`, `t.hour`, `dt.offset`,
  `dt.epochMillis`, `dur.months`, `dur.minutesOfHour`. Arithmetic: temporal `±` duration (months
  first, clamped to the month's end; then days; then seconds), duration `±` duration, duration
  `*` and `/` a number; `duration.between(a, b)`, `duration.inMonths/inDays/inSeconds`,
  `datetime.fromepoch(s, ns)`, `datetime.fromepochmillis(ms)`, `date.truncate('week', d,
  {dayOfWeek: 2})` and the other `*.truncate` functions (`millennium` … `microsecond`). Output
  follows Neo4j: `12:00`, not `12:00:00`; durations drop trailing zeros (`PT0.5S`). Values of one kind compare (zoned
  values by instant: `datetime('…T01:00+01:00') = datetime('…T00:00Z')`); durations only test
  equality. They can be stored as properties (and in lists) and indexed for equality.
  **Time zones** are UTC offsets (`+01:00`, `+02:05:59`) or IANA names
  (`datetime('2015-07-21T21:40[Europe/Paris]')`, `datetime({…, timezone: 'Europe/Stockholm'})`,
  `datetime.statement('Asia/Tokyo')`). A named zone decides the offset from its rules and
  history (daylight saving time, local mean time before 1900): `dt.timezone` is the name,
  `dt.offset` the offset. A local time in a gap moves on by the gap; in an overlap the offset
  given (or else the earlier one) wins. Adding days or months moves the wall clock, adding
  hours moves the instant. The time zone database (IANA 2026f, all 598 zones) is built into
  the binary by the `jiff-tzdb` crate, the same on every platform (the system's
  `zoneinfo` is not read); `cargo update -p jiff-tzdb` takes a newer release
* **Spatial values:** 2D and 3D points, Cartesian (`point({x: 1, y: 2})`,
  `point({x: 1, y: 2, z: 3})`) or WGS-84 (`point({longitude: 12.5, latitude: 56.1})`, with
  `height` for 3D), or chosen with `crs: 'cartesian' | 'cartesian-3d' | 'wgs-84' | 'wgs-84-3d'`
  or `srid: 7203 | 9157 | 4326 | 4979`. A null coordinate gives null. Fields `x`, `y`, `z`,
  `longitude`, `latitude`, `height`, `crs`, `srid`. `point.distance(a, b)`: straight line for
  Cartesian points, haversine metres for geographic ones (height difference added in 3D); null
  across coordinate systems. `point.withinBBox(p, lowerLeft, upperRight)`, where a geographic box
  may cross the 180th meridian. Points test equality but do not compare with `<` (null); `ORDER BY`
  sorts them after paths and before temporal values. They can be stored as properties (and in
  lists) and indexed for equality; HTTP returns them as
  `{"$type": "point", "crs": …, "srid": …, "x": …, "y": …}`. `CREATE POINT INDEX [name] [IF NOT
  EXISTS] FOR (n:L) ON (n.p)` (also `FOR ()-[r:T]-() ON (r.p)`; ``OPTIONS {indexConfig:
  {`spatial.cartesian.min`: [x, y], …}}`` is accepted and ignored) indexes point properties, and
  `MATCH` starts with an index seek for `point.distance(n.p, $c) < $r` (or `<=`, either way
  round) and `point.withinBBox(n.p, $lowerLeft, $upperRight)` in its `WHERE`. A grid per
  coordinate system, sized to the points, is kept in memory for the last commit and updated
  with each commit's changes; inside a transaction, and in queries that write, the query
  scans the label instead
* **Time series** ([guide](TimeSeries.md)): a series (`valueType` gives `SERIES NOT NULL`) is points in time order with
  named columns of floats. `ts.create` makes one from lists, `ts.fromRows` from maps and
  `ts.fromJson` from JSON text ([Creating time series](#creating-time-series)), which `ts.toJson`
  writes. `ts.at`, `ts.toRows` and others read one ([Reading time series](#reading-time-series)),
  and `size` gives its number of points. In Rust, `SeriesBuilder` makes one to pass as a
  parameter. It can be stored as a property (not in lists) and read back. Two series are
  equal if their columns, time zone and points are, gaps included; they do not compare with `<`
  (null), and `ORDER BY` sorts them after points and before temporal values. Indexes skip them:
  a search for a series, and a uniqueness check of one, scans the label or relationship type
* **Text embeddings:** `vector.embed(text, model?, options?)` returns the embedding of a text
  by a local model, in a server with models installed ([Text embeddings](Embeddings.md)).
  bge-m3 also gives lexical weights and a vector per token, `vector.embedSparse` and
  `vector.embedMulti`, scored with `vector.sparseScore(a, b)` and `vector.maxSim(q, d)`.
* **Vectors:** a vector is a list of numbers. `vector.similarity.cosine(a, b)` and
  `vector.similarity.euclidean(a, b)` score in [0, 1] as Neo4j does (`(1 + cos) / 2`,
  `1 / (1 + d²)`). ``CREATE VECTOR INDEX name [IF NOT EXISTS] FOR (n:L) ON n.p OPTIONS
  {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}`` (or
  `'euclidean'`; also `FOR ()-[r:T]-() ON r.p`) indexes the entities whose property is a list
  of exactly that many numbers (non-zero for cosine); anything else is skipped, never refused.
  `CALL db.index.vector.queryNodes('name', k, $vector) YIELD node, score` (and
  `db.index.vector.queryRelationships(…) YIELD relationship, score`) returns the k most similar,
  best first. The index is exact: the same entities and scores as `ORDER BY
  vector.similarity.cosine(n.p, $vector) DESC LIMIT k`. Read queries share an f32 copy of the
  vectors of the last commit (about 4 bytes per dimension per entity, built on the first query
  and updated with each commit's changes); inside a transaction the query scans what the transaction sees. With `gpu = true` in `[queries]`
  the scores are computed on the GPU (the vectors stay on the device between queries), then the
  rows near the cut are re-scored exactly, so the results do not change: on an RX 5700 XT,
  200,000 768-dimensional vectors answer in about 6 ms against 43 ms on 4 CPU threads
  (`vecbench`). `MATCH (d:L) SEARCH d IN (VECTOR INDEX name FOR $vector [WHERE filter] LIMIT k)
  [SCORE AS s]` finds the k most similar that pass a filter on the properties the index
  declares (`… ON n.p WITH [n.a, n.b]`). `vector.type: 'sparse'` (`ON (n.tokens, n.weights)`)
  and `vector.type: 'multi'` index lexical weights and a vector per token, searched with
  `vector.embedSparse` / `vector.embedMulti` output and scored as `vector.sparseScore` /
  `vector.maxSim`. More in [Vector search](Vectors.md).
* **Full-text:** ``CREATE FULLTEXT INDEX name [IF NOT EXISTS] FOR (n:A|B) ON EACH [n.p, n.q]
  [OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}]`` (also `FOR ()-[r:A|B]-()`)
  indexes STRING and LIST<STRING> properties. `CALL db.index.fulltext.queryNodes('name',
  'matrix AND "blade runner"', {limit: 10}) YIELD node, score` (and `queryRelationships`)
  returns the matches best first, scored with BM25. Lucene's classic query syntax (`AND` /
  `OR` / `NOT`, `+` / `-`, phrases, `field:`, `*` / `?` wildcards, fuzzy `~`, boosts `^n`)
  and seven analyzers (`standard-no-stop-words`, `standard`, `english`, `simple`, `stop`,
  `whitespace`, `keyword`; `db.index.fulltext.listAvailableAnalyzers()`). The inverted index
  is kept in memory and updated with each commit. More in [Full-text search](FullText.md).

## Creating time series

This section and those below are the reference of all `ts.*` functions. The guide
[Time series](TimeSeries.md) shows how they go together, from the first series to a graph of them.

`ts.create(times, values, options)` takes a list of times and a list of numbers as long. The
column is named `value`:

```cypher
RETURN ts.create(
  [datetime('2024-01-02T09:00Z'), datetime('2024-01-02T09:01Z'), datetime('2024-01-02T09:02Z')],
  [101.5, null, 102])
```
```json
{"$type":"series",
 "times":["2024-01-02T09:00Z","2024-01-02T09:01Z","2024-01-02T09:02Z"],
 "columns":{"value":[101.5,null,102.0]}}
```

A map of lists makes several columns, in the order of their names:

```cypher
RETURN ts.create([1704186000, 1704186060], {volume: [300, 250], close: [101.5, 102]},
  {unit: 's', timezone: 'Europe/Prague'})
```
```json
{"$type":"series","zone":"Europe/Prague",
 "times":["2024-01-02T09:00Z","2024-01-02T09:01Z"],
 "columns":{"close":[101.5,102.0],"volume":[300.0,250.0]}}
```

`ts.fromRows(rows, options)` takes a list of maps, one per point, such as `collect()` gives:

```cypher
CREATE (acme:Stock {symbol: 'ACME'})
WITH acme
UNWIND [['2024-01-03', 102, 250], ['2024-01-02', 101.5, 300], ['2024-01-04', 99, null]] AS day
WITH acme, collect({time: date(day[0]), close: day[1], volume: day[2]}) AS rows
SET acme.prices = ts.fromRows(rows, {columns: ['close', 'volume']})
RETURN acme.prices
```
```json
{"$type":"series",
 "times":["2024-01-02T00:00Z","2024-01-03T00:00Z","2024-01-04T00:00Z"],
 "columns":{"close":[101.5,102.0,99.0],"volume":[300.0,250.0,null]}}
```

The key `time` holds the time. The other keys are the columns, in the order of their names. A row
without one of them has a gap there. With `columns`, only the keys listed are read, in that order,
and one that no row has gives a column of gaps.

| Option | Default | |
|--------|---------|-|
| `unit` | none | the unit of integer times since 1970 (UTC): `'s'`, `'ms'`, `'us'` or `'ns'`. Integers without it are an error |
| `timezone` | none | a named zone, such as `'Europe/Prague'` (not an offset): the zone of the series, in which local times and dates are read |
| `duplicates` | `'last'` | which of several points at the same time to keep, whole: the `'last'` or the `'first'` given; or `'error'` |
| `time` | `'time'` | `ts.fromRows` only: the key of the time |
| `columns` | all keys | `ts.fromRows` only: the columns and their order |

* **Times** are `datetime`, `localdatetime`, `date` (its midnight) or integers, in any order, from
  1677-09-21 to 2262-04-11. Without `timezone`, local times and dates are UTC. With one, they
  follow the rules of `datetime({…, timezone: …})`: a time that the clocks skip moves on by the gap,
  and of one that comes twice it is the earlier. A `datetime` is the instant it says, and its zone
  is not taken over: only `timezone` gives the series one. Strings are refused: use `datetime()`
* **Values** are integers, floats or null, which is a gap, as is NaN. They are stored as floats, so
  integers beyond 2^53 lose precision
* **Null:** a null `times`, `values` or `rows` gives null. A null time in them is an error
* **Empty lists** give a series without points. `ts.fromRows([])` gives null, as nothing tells its
  columns, unless `columns` does
* **Options** that are null, or a null map, take the defaults. Unknown ones are an error
* **Long lists:** the query's timeout, cancelling and memory limit hold while they are read, and
  while the points are then sorted. `ts.create` makes a series of a million points in about 0.1 s
  from lists that are there, and the series takes 8 bytes per point for the time and for each
  column. The maps for `ts.fromRows` take far more: a million with two columns about 0.8 GB

### Time series from rows

`ts.collect(time, value, options)` is an aggregate, like `collect()`: it makes one series per
group, with a point per row. A number as value gives the column `value`:

```cypher
UNWIND [['ACME', 60, 102], ['ACME', 0, 101.5], ['INIT', 0, 7]] AS bar
WITH bar[0] AS symbol, ts.collect(1704186000 + bar[1], bar[2], {unit: 's'}) AS close, count(*) AS bars
RETURN collect({symbol: symbol, bars: bars, first: ts.first(close)})
```
```json
[{"bars":2,"first":{"time":"2024-01-02T09:00Z","value":101.5},"symbol":"ACME"},
 {"bars":1,"first":{"time":"2024-01-02T09:00Z","value":7.0},"symbol":"INIT"}]
```

A map gives a column per key, in the order of their names. Rows may have different keys: a point has
gaps in the columns that its row did not have.

```cypher
UNWIND [{day: '2024-01-03', close: 102, volume: 250}, {day: '2024-01-02', close: 101.5}] AS row
RETURN ts.collect(date(row.day), {close: row.close, volume: row.volume})
```
```json
{"$type":"series",
 "times":["2024-01-02T00:00Z","2024-01-03T00:00Z"],
 "columns":{"close":[101.5,102.0],"volume":[null,250.0]}}
```

`LOAD CSV` gives strings, so convert them:

```text
LOAD CSV WITH HEADERS FROM 'file:///bars.csv' AS row
WITH row.symbol AS symbol, ts.collect(datetime(row.at), toFloat(row.close)) AS close
MERGE (s:Stock {symbol: symbol}) SET s.close = close
```

* **Times** and values are as in `ts.create`, and rows may come in any order. The options are its
  `unit`, `timezone` and `duplicates`, and must be the same in all rows of a group
* **Duplicates:** the last of several rows at the same time is kept, in the order of the rows. If that
  matters, set the order with `WITH … ORDER BY` before
* **A null time** skips its row, as other aggregates skip null. **A null value** or map is a gap, as in
  `ts.create`
* **No rows** (or only skipped ones) give null
* **`DISTINCT`** leaves out rows with the same time and value as one before
* **Many rows** are cheap: the points are collected as numbers, not as a list of maps. A million rows
  with two columns take about 60 MB, where `ts.fromRows(collect({…}))` takes 0.9 GB

### Time series from and to JSON

`ts.fromJson(text, options)` reads JSON text, such as a property that holds one:

```cypher
CREATE (s:Stock {pricesJson: '[{"t":1704186000000,"c":101.5},{"t":1704186060000,"c":"102"}]'})
SET s.prices = ts.fromJson(s.pricesJson, {time: 't', unit: 'ms'})
RETURN s.prices
```
```json
{"$type":"series",
 "times":["2024-01-02T09:00Z","2024-01-02T09:01Z"],
 "columns":{"c":[101.5,102.0]}}
```

It takes the options of `ts.fromRows`. The text may be:

* **A list of objects,** one per point, read as `ts.fromRows` reads maps
* **A list of arrays,** one per point: the time, then a value, whose column is named `value`. With
  more values, `columns` must name them in their order; elements after those are passed over. In
  `columns`, null passes over an element, and the time key (`time`, or what the option `time` says)
  stands for the time if that is not the first element
* **An object of lists:** the times under the time key, and a list per column, all as long.
  Columns are in the order of their names, or as `columns` lists them
* **The form that `ts.toJson` writes** and query results have: `{"$type":"series",…}`, with its own
  `zone`, `unit` and order of columns. The option `timezone` wins over the zone, and `columns`
  picks columns. `unit` is only used if the text has none, `time` not at all

```cypher
RETURN ts.fromJson('[[1704186000.5, "ACME", "101.5", 7, true], [1704186060, "ACME", null, 8, true]]',
  {unit: 's', timezone: 'Europe/Prague', columns: [null, 'close', 'volume']})
```
```json
{"$type":"series","zone":"Europe/Prague",
 "times":["2024-01-02T09:00:00.500Z","2024-01-02T09:01Z"],
 "columns":{"close":[101.5,null],"volume":[7.0,8.0]}}
```

* **Times** are numbers in `unit`, or ISO 8601 strings. A number may have a fraction, which counts as
  written, rounded to the nanosecond. With `unit`, a string of digits is a number too, so an ISO
  date needs its dashes then. An ISO string without an offset is local: in `timezone`, or UTC
* **Values** are numbers, null (a gap), and strings that hold a number, as some exchanges send them,
  or `"NaN"`, `"Infinity"` and `"-Infinity"`. Anything else, such as a symbol, is an error
  unless `columns` leaves it out
* **Null** text, the JSON `null`, and `[]` without `columns` give null
* **Errors** name the byte of bad JSON, or the place of bad content, such as `[3].close`. Nesting
  deeper than 127 levels is refused
* **Long texts** are read without making maps: a million objects with a time and a value (31 MB of
  text) take about 0.15 s, and 32 MB of memory besides the text. The query's timeout, cancelling and
  memory limit hold in all `ts.*` functions: a call that would take far more memory than the
  query may hold fails before it has taken it

`ts.toJson(series, options)` writes a series as JSON text, with times in UTC and gaps as null:

```cypher
RETURN ts.toJson(ts.create([1704186000, 1704186060], [101.5, null], {unit: 's'}))
```
```json
{"$type":"series",
 "times":["2024-01-02T09:00Z","2024-01-02T09:01Z"],
 "columns":{"value":[101.5,null]}}
```

```cypher
RETURN ts.toJson(ts.create([1704186000, 1704186060], [101.5, null], {unit: 's'}),
  {shape: 'rows', unit: 'ms', time: 't'})
```
```json
[{"t":1704186000000,"value":101.5},
 {"t":1704186060000,"value":null}]
```

| Option | Default | |
|--------|---------|-|
| `shape` | `'series'` | `'series'`, which `ts.fromJson` reads back as an equal series, or `'rows'`: a list of objects, which do not tell the zone and the order of the columns |
| `unit` | none | writes times as integers in `'s'`, `'ms'`, `'us'` or `'ns'` instead of strings. A time that is not a whole number of them is an error. Many readers of JSON lose digits of `'ns'` |
| `time` | `'time'` | for `'rows'`: the key of the time. It is an error if a column has the same name |

Values read back bit for bit. JSON has no number for an infinite value, so that is written as
the string `"Infinity"` or `"-Infinity"`.

### Reading time series

| Function | Gives |
|----------|-------|
| `ts.toRows(s, options)` | a list of maps, one per point: its `time` and a key per column |
| `ts.first(s, options)`, `ts.last(s, options)` | the first and the last of these maps |
| `ts.at(s, time, mode, options)` | the map of the point at a time, as below |
| `ts.times(s)` | the list of times |
| `ts.values(s, column)` | the list of a column's values. `column` may be left out if there is only one |
| `ts.columns(s)` | the names of the columns, in their order |
| `ts.info(s)` | a map: `points` (their number), `first` and `last` (times), `columns`, `zone` and `gaps` (their number per column) |
| `size(s)` | the number of points |

```cypher
WITH ts.create([1704186000, 1704186060], {close: [101.5, null], volume: [300, 250]},
  {unit: 's', timezone: 'Europe/Prague'}) AS s
RETURN {rows: ts.toRows(s), volumes: ts.values(s, 'volume'), info: ts.info(s), size: size(s)}
```
```json
{"info":{"columns":["close","volume"],"first":"2024-01-02T10:00+01:00[Europe/Prague]",
  "gaps":{"close":1,"volume":0},"last":"2024-01-02T10:01+01:00[Europe/Prague]",
  "points":2,"zone":"Europe/Prague"},
 "rows":[
  {"close":101.5,"time":"2024-01-02T10:00+01:00[Europe/Prague]","volume":300.0},
  {"close":null,"time":"2024-01-02T10:01+01:00[Europe/Prague]","volume":250.0}],
 "size":2,
 "volumes":[300.0,250.0]}
```

* **Times** are `datetime` values in the zone of the series, or in UTC without one. Gaps are null
* **A column named `time`** would clash with the time in a map, which is an error. The option `time`
  gives the time another key: `ts.toRows(s, {time: 'at'})`
* **An empty series** gives empty lists, and null for `ts.first`, `ts.last`, `ts.at` and the times in
  `ts.info`. A null series gives null
* **Back again:** `ts.fromRows(ts.toRows(s), {timezone: ts.info(s).zone, columns: ts.columns(s)})`
  equals `s`

`ts.at(s, time, mode, options)` finds a point by binary search, so it is fast in long series. The
time is as in `ts.create`: local times and dates are read in the zone of the series, and integers
need the option `unit`. If no point has exactly that time, the mode says which one is given:

| Mode | Between two points | Before the first | After the last |
|------|--------------------|------------------|----------------|
| `'previous'` (default) | the one before | null | the last |
| `'next'` | the one after | the first | null |
| `'nearest'` | the nearer one, the earlier if both are as near | the first | the last |
| `'linear'` | values on the line between the two, at the time asked for | null | null |
| `'exact'` | null | null | null |

```cypher
WITH ts.create([date('2024-01-02'), date('2024-01-04')], [100, 104]) AS s
RETURN {previous: ts.at(s, date('2024-01-03')), linear: ts.at(s, date('2024-01-03'), 'linear')}
```
```json
{"linear":{"time":"2024-01-03T00:00Z","value":102.0},
 "previous":{"time":"2024-01-02T00:00Z","value":100.0}}
```

The `time` in the map is that of the point found, so it tells how old a value is. A gap in that point
stays null: no mode looks further for a value. With `'linear'`, a column is null if either
point has a gap in it.

### Cutting and reshaping time series

These functions make a new series and leave the one given as it is:

| Function | Gives |
|----------|-------|
| `ts.slice(s, from, to, options)` | the points from the time `from` on and before `to`. Null, or no `to`, leaves a side open |
| `ts.tail(s, n)` | the last `n` points |
| `ts.tail(s, duration)` | the points later than that long before the last one |
| `ts.filter(s, column, op, value)` | the points whose value in the column compares so with a number. `op` is `'='`, `'<>'`, `'<'`, `'<='`, `'>'` or `'>='` |
| `ts.select(s, columns)` | only these columns, in this order: a name or a list of names |
| `ts.drop(s, columns)` | all columns but these |
| `ts.rename(s, {old: 'new'})` | the columns under new names, in their old order |
| `ts.shift(s, n)` | the values `n` points later (earlier if negative), at the same times. Places that get no value are gaps |
| `ts.shift(s, duration)` | the points that much later (earlier if negative) |

```cypher
WITH ts.create([date('2024-01-02'), date('2024-01-03'), date('2024-01-04')], {close: [100, 104, 103], volume: [7, null, 9]}) AS s
RETURN {
  slice: ts.times(ts.slice(s, date('2024-01-02'), date('2024-01-04'))),
  days: ts.times(ts.tail(s, duration('P2D'))),
  busy: ts.times(ts.filter(s, 'volume', '>=', 7)),
  previous: ts.values(ts.shift(s, 1), 'close'),
  tomorrow: ts.first(ts.shift(ts.select(s, 'close'), duration('P1D')))
}
```
```json
{"busy":["2024-01-02T00:00Z","2024-01-04T00:00Z"],
 "days":["2024-01-03T00:00Z","2024-01-04T00:00Z"],
 "previous":[null,100.0,104.0],
 "slice":["2024-01-02T00:00Z","2024-01-03T00:00Z"],
 "tomorrow":{"close":100.0,"time":"2024-01-03T00:00Z"}}
```

All new names count at once, so two columns can swap theirs:

```cypher
RETURN ts.rename(ts.create([0], {bid: [2], ask: [1]}, {unit: 's'}), {bid: 'ask', ask: 'bid'})
```
```json
{"$type":"series","times":["1970-01-01T00:00Z"],"columns":{"bid":[1.0],"ask":[2.0]}}
```

* **Times** in `ts.slice` are as in `ts.at`: integers need the option `unit`. If `to` is not after
  `from`, the series is empty
* **Durations** with months or days follow the calendar of the series' zone, or UTC without one: a day
  may have 23 or 25 hours. The point exactly as long ago as the duration is not in `ts.tail`, so
  `duration('PT5M')` gives 5 points of a series with one a minute. In `ts.tail`, months go back from the last
  day of a month to a last day, as in the [windows](#rolling-windows) of `ts.rolling`
* **Months in `ts.shift`** move each point to the same day of another month, as in `date + duration`: from
  28 February to 28 March. So a series on last days of months does not stay one
* **Points that meet** after `ts.shift` are an error, unless the option `duplicates` says to keep the
  `'last'` or the `'first'` of them. 30 and 31 January both move to the end of February with
  `duration('P1M')`. With a time zone, days can bring together times in the hour that the clocks
  repeat or skip; `duration('PT24H')` avoids that. Points that change their order are sorted. A
  time that would leave the range of a series is an error
* **Gaps** never pass `ts.filter`, not even `'<>'`
* **Columns** that do not exist are an error, and so are two of the same name and a series without
  any
* **Null** as any argument gives null, except for the times of `ts.slice`. An empty series works
* **Memory:** what does not change is shared with the series given, so that slices and other columns of
  a long series are cheap. Stored in a property, each is a series of its own

### Gaps and missing points

Two things can be missing in a time series:

* **a value**, where a point is there but has null in a column. That is a gap, for `ts.fill` and
  `ts.dropGaps`
* **a whole point**, where a time that you would expect is not in the series at all. `ts.gaps` finds
  those

| Function | Gives |
|----------|-------|
| `ts.fill(s, 'previous', options)` | the series with each gap filled with the value before it |
| `ts.fill(s, 'next', options)` | with the value after it |
| `ts.fill(s, 'linear', options)` | with values on the line between the two, by time as in `ts.at` |
| `ts.fill(s, number, options)` | with this number |
| `ts.dropGaps(s, options)` | the points without a gap |
| `ts.gaps(s, step)` | a list of maps, one for each two neighbours further apart than `step`, a duration or a period such as `'1d'`: their times `from` and `to`, and how many points are `missing` between them |

```cypher
WITH ts.create([date('2024-01-02'), date('2024-01-03'), date('2024-01-04'), date('2024-01-08')], {close: [100, null, null, 106], volume: [null, 7, 9, 8]}) AS s
RETURN {
  previous: ts.values(ts.fill(s, 'previous'), 'close'),
  linear: ts.values(ts.fill(s, 'linear'), 'close'),
  one: ts.values(ts.fill(s, 'next', {limit: 1}), 'close'),
  zero: ts.values(ts.fill(s, 0, {columns: ['volume']}), 'volume'),
  whole: ts.times(ts.dropGaps(s)),
  missing: ts.gaps(s, '1d')
}
```
```json
{"linear":[100.0,101.0,102.0,106.0],
 "missing":[{"from":"2024-01-04T00:00Z","missing":3,"to":"2024-01-08T00:00Z"}],
 "one":[100.0,null,106.0,106.0],
 "previous":[100.0,100.0,100.0,106.0],
 "whole":["2024-01-08T00:00Z"],
 "zero":[0.0,7.0,9.0,8.0]}
```

* **Ends:** a gap at the start has no value before it, and one at the end none after it. They stay
  gaps if the filling needs that value, `'linear'` both. A number fills them too
* **Option `limit`** of `ts.fill` is the most points to fill in one gap. A longer gap is filled in
  part: the points next to the value they get, so the last ones for `'next'`, and otherwise the first
  ones. The rest stay gaps
* **Option `columns`** of `ts.fill` and `ts.dropGaps` is a list of the columns to look at; all without
  it
* **Option `when`** of `ts.dropGaps` is `'any'` (default), which drops a point with a gap in any of the
  columns, or `'all'`, which drops it only if all of them have one
* **Missing points** are the times one step, two steps and so on after `from` that are before `to`.
  Steps are durations or [periods](#periods) such as `'5m'`, `'1d'` or `'1mo'`, here also longer than
  a day in hours. With months or days, they follow the calendar of the series' zone, or UTC without
  one. `ts.gaps` knows no weekends or holidays, and does not see what is missing before the first point
  or after the last
* **Ends of months:** from the last day of a month, a step of months (or quarters, or years) goes to a last
  day: from 29 February to 31 March, and not to 29 March. So points at the end of each month have no false
  gaps, nor have those on the 29th or 30th that February moves to its last day. From other days, and with
  days or a time in the step as in `duration('P1M1D')`, months go to the same day
* **Null** instead of the series, the filling or the step gives null. An empty series works

### Changes and running totals

These functions work on every column and keep the times. `n` is a number of points, 1 without it:

| Function | Gives at each point |
|----------|---------------------|
| `ts.diff(s, n)` | the value minus the one `n` points before |
| `ts.pctChange(s, n)` | that difference divided by the value before. A fraction, not percent: `0.05` is 5 % |
| `ts.logReturn(s, n)` | the natural logarithm of the value divided by the one before |
| `ts.cumSum(s)` | the sum of all values so far |
| `ts.cumProd(s)` | their product |
| `ts.cumMax(s)`, `ts.cumMin(s)` | the largest and the smallest of them |

```cypher
WITH ts.create([1, 2, 3, 4, 5], [100, 125, null, 150, 75], {unit: 's'}) AS s
RETURN {
  diff: ts.values(ts.diff(s)),
  two: ts.values(ts.diff(s, 2)),
  change: ts.values(ts.pctChange(s)),
  sum: ts.values(ts.cumSum(s)),
  max: ts.values(ts.cumMax(s))
}
```
```json
{"change":[null,0.25,null,null,-0.5],
 "diff":[null,25.0,null,null,-75.0],
 "max":[100.0,125.0,null,150.0,150.0],
 "sum":[100.0,225.0,null,375.0,450.0],
 "two":[null,null,null,25.0,null]}
```

* **Points, not time:** `n` counts the points that are there. After a weekend, `ts.diff` compares
  Monday with Friday
* **The first `n` points** have none to compare with, and are gaps. `n` must be above zero; to look at
  later points, move the values with `ts.shift(s, -n)`
* **Gaps:** a change from or to a gap is a gap, and others are not affected. A total is a gap where the
  value is one, and goes on after it with the total so far. To compare with the last value there is,
  fill gaps first with `ts.fill(s, 'previous')`
* **No result:** a change relative to zero, and the logarithm of a ratio that is zero, negative or
  relative to zero, are gaps, not errors or infinite values. So they do not spoil a sum of changes.
  Between two negative values both functions work, but a loss that shrinks from -2 to -1 is a change of
  `-0.5`
* **Accuracy:** `ts.cumSum` carries rounding errors along, so that long sums do not drift: a million
  times 0.1 is 100000.0. The other functions round once per step
* **Null** instead of the series or `n` gives null. An empty series works

### Arithmetic on time series

`+`, `-`, `*`, `/`, `%` and `^` work between a series and a number, in both orders, and between two
series. `-s` changes every sign. These functions work on each value by itself:

| Function | Gives |
|----------|-------|
| `ts.abs(s)` | the absolute values |
| `ts.log(s, base)` | the logarithms, natural ones without `base` |
| `ts.round(s, digits)` | the values rounded to so many decimal places, as `round()` does; whole numbers without `digits` |
| `ts.clip(s, lower, upper)` | the values, but `lower` for those below it and `upper` for those above. Null leaves a side open |

```cypher
WITH ts.create([1, 2, 3], {close: [100, 104, 102], open: [98, 100, null]}, {unit: 's'}) AS prices,
     ts.create([2, 3, 4], [0.5, 0.25, 1], {unit: 's'}) AS rate
RETURN {
  number: ts.values(prices * 2 + 1, 'close'),
  factor: ts.toRows(prices * rate),
  columns: ts.values(ts.select(prices, 'close') - ts.select(prices, 'open')),
  zero: ts.values(1 / (prices - 100), 'close'),
  clipped: ts.values(ts.clip(prices, null, 103), 'close')
}
```
```json
{"clipped":[100.0,103.0,102.0],
 "columns":[2.0,4.0,null],
 "factor":[{"close":52.0,"open":50.0,"time":"1970-01-01T00:00:02Z"},
           {"close":25.5,"open":null,"time":"1970-01-01T00:00:03Z"}],
 "number":[201.0,209.0,205.0],
 "zero":[null,0.25,0.5]}
```

* **Times:** the result of two series has the times that both have. To keep others too, put both into one
  with `ts.join` and its option `fill`, and compute with its columns
* **Columns** of the same name go together, in the order of the series on the left. A series with one
  column goes with every column of the other, whatever it is called. If both have one, the result has
  the name on the left. Any other column that only one of them has is an error; `ts.select` and
  `ts.rename` help
* **Gaps:** a gap in either gives a gap. So does a division by zero, and any result that is no number,
  such as the logarithm of zero or the root of a negative number. `s % 0` and `0 ^ -1` divide by zero too
* **Values are floats,** so `s / 2` never cuts off, and numbers too large become infinite, not an error
* **Time zones:** a series without one takes that of the other. Two different ones are an error
* **Null** as an operand gives null. A list plus a series still appends it to the list. Other types are
  an error
* **Memory:** the result shares its times with the series on the left if both have the same

### Combining time series

`ts.merge(list, options)` makes one series with the points of all in the list, such as one per month.
Its columns are all that any of them has. A column that a series does not have is a gap at its points:

```cypher
WITH ts.create([date('2024-01-30'), date('2024-01-31')], {close: [100, 104]}) AS january,
     ts.create([date('2024-01-31'), date('2024-02-01')], {close: [105, 103], volume: [7, 9]}) AS february
RETURN ts.merge([january, february])
```
```json
{"$type":"series",
 "times":["2024-01-30T00:00Z","2024-01-31T00:00Z","2024-02-01T00:00Z"],
 "columns":{"close":[100.0,105.0,103.0],"volume":[null,7.0,9.0]}}
```

| Option | Default | Meaning |
|--------|---------|---------|
| `duplicates` | `'last'` | what a column gets when several series have a value at the same time: that of the `'last'` or the `'first'` of them in the list; their `'sum'`, `'avg'`, `'min'` or `'max'`; or `'error'` |
| `timezone` | that of the series | the time zone of the new series |

Gaps never hide a value. Each column is settled for itself, among the series that have a value there:
`'last'` takes the last one, and `'avg'` divides by their number. It is a gap only if all have one.
`ts.create` and `ts.fromRows` differ: their `duplicates` keeps whole points.

`ts.join(list, options)` puts the columns of all series side by side, at the same times. It joins
prices with volumes, say, or a series with something computed from it:

```cypher
WITH ts.create([1, 2, 4], {close: [100, 104, 103]}, {unit: 's'}) AS prices,
     ts.create([2, 3], {volume: [7, 9]}, {unit: 's'}) AS volumes
RETURN {
  outer: ts.toRows(ts.join([prices, volumes])),
  filled: ts.toRows(ts.join([prices, volumes], {how: 'left', fill: 'previous'})),
  change: ts.last(ts.join([prices, ts.diff(prices)], {prefixes: ['', 'diff_']}))
}
```
```json
{"change":{"close":103.0,"diff_close":-1.0,"time":"1970-01-01T00:00:04Z"},
 "filled":[{"close":100.0,"time":"1970-01-01T00:00:01Z","volume":null},
           {"close":104.0,"time":"1970-01-01T00:00:02Z","volume":7.0},
           {"close":103.0,"time":"1970-01-01T00:00:04Z","volume":9.0}],
 "outer":[{"close":100.0,"time":"1970-01-01T00:00:01Z","volume":null},
          {"close":104.0,"time":"1970-01-01T00:00:02Z","volume":7.0},
          {"close":null,"time":"1970-01-01T00:00:03Z","volume":9.0},
          {"close":103.0,"time":"1970-01-01T00:00:04Z","volume":null}]}
```

| Option | Default | Meaning |
|--------|---------|---------|
| `how` | `'outer'` | the times to keep: those of any series (`'outer'`), those that all have (`'inner'`), or those of the first (`'left'`) |
| `fill` | gaps | what a series gets at a time where it has no point: `'previous'`, `'next'`, `'linear'` or a number, as in `ts.fill` |
| `prefixes` | none | a list with a string for each series, which is put before its column names. It may be empty |
| `timezone` | that of the series | the time zone of the new series |

* **Equal times** are needed for a match: a second apart is not one. `fill` helps there, and so does
  [`ts.asof`](#matching-the-nearest-points)
* **`fill`** looks at the series' own points before and after the time, as `ts.at` does, also at those
  whose times are not in the result. Gaps that were in a series stay, and a gap in the point it takes
  the value from gives a gap. To fill those too, use `ts.fill` first
* **Columns** of the same name in two series are an error, unless `prefixes` makes them differ

For both functions:

* **Time zones:** a series without one takes that of the others. Two different ones are an error,
  unless the option `timezone` names one. Points are at the same time if the instants are equal,
  whatever the zones
* **Null** instead of the list, and an empty list, give null. In the list, `ts.merge` leaves nulls out,
  and gives null if there is nothing else. `ts.join` gives null, as the columns of a missing series are
  not known
* **Empty series** add their columns, but no points. An `'inner'` join with one is empty
* **Memory:** `ts.merge` shares long stretches without points of other series, so putting months
  together is cheap. `ts.join` shares times and values where series have the same times

### Matching the nearest points

`ts.asof(a, b, options)` is for series whose times differ, such as trades and quotes. It gives the points of
`a`, and beside its columns those of `b` from the last point at or before each time:

```cypher
WITH ts.create([10, 20, 30], {price: [100, 101, 99]}, {unit: 's'}) AS trades,
     ts.create([8, 19, 20, 24], {bid: [99, 100, 102, 98]}, {unit: 's'}) AS quotes
RETURN {
  before: ts.toRows(ts.asof(trades, quotes, {age: 'seconds'})),
  strict: ts.values(ts.asof(trades, quotes, {exact: false}), 'bid'),
  recent: ts.values(ts.asof(trades, quotes, {tolerance: '5s'}), 'bid'),
  nearest: ts.values(ts.asof(trades, quotes, {direction: 'nearest'}), 'bid')
}
```
```json
{"before":[{"bid":99.0,"price":100.0,"seconds":2.0,"time":"1970-01-01T00:00:10Z"},
           {"bid":102.0,"price":101.0,"seconds":0.0,"time":"1970-01-01T00:00:20Z"},
           {"bid":98.0,"price":99.0,"seconds":6.0,"time":"1970-01-01T00:00:30Z"}],
 "nearest":[99.0,102.0,98.0],
 "recent":[99.0,102.0,null],
 "strict":[99.0,100.0,98.0]}
```

| Option | Default | Meaning |
|--------|---------|---------|
| `direction` | `'backward'` | the point of `b` that matches a time: the last one at or before it (`'backward'`), the first one at or after it (`'forward'`), or the closer of the two (`'nearest'`) |
| `tolerance` | none | the longest time between the two, a duration or a [period](#periods) such as `'5s'`. A match further away gives gaps |
| `exact` | `true` | `false` leaves out points of `b` at the very time, as a quote with the time of a trade may in truth have come after it |
| `age` | none | the name of a further column, with the seconds from the matched point to the time |
| `prefixes` | none | two strings to put before the column names of `a` and of `b`, as in `ts.join` |
| `timezone` | that of the series | the time zone of the new series |

* **Nothing from later** is used unless `direction` says so: with `'backward'`, the result at a time stays the
  same whatever comes after it in `b`
* **`'nearest'`** takes the earlier point if both are as close, as `ts.at` does
* **`tolerance`** is counted back from the later of the two points, and a point exactly that far away
  matches. Months and days follow the calendar of the new series' zone, or UTC: with `'1mo'`, 29 February
  matches 31 March, and 28 February does not
* **A gap** in the matched point stays a gap, as in `ts.at` and `ts.join`. To get the last value before it
  instead, use `ts.dropGaps(b)`, or `ts.fill(b, 'previous')` if `b` has several columns
* **`ts.join`** with `{how: 'left', fill: 'previous'}` gives the same as `ts.asof` without options. The other
  options are only here
* **`age`** is 0 for equal times, and negative for a point after the time. It is a gap without a match. As a
  float it is exact to the microsecond for ages up to 200 years, and to the nanosecond up to 50 days
* **Names** that both series have, or that `age` repeats, are an error unless `prefixes` makes them differ
* **Time zones**, null and empty series are as in `ts.join`: with an empty `b`, its columns are gaps
* **Memory:** the times and columns of `a` are shared, not copied

### Combining the time series of many rows

These aggregates make one series of those in the rows of a group, like `sum()` does of numbers:

| Function | Gives |
|----------|-------|
| `ts.sumAll(s, options)` | per time and column, the sum |
| `ts.avgAll(s, options)` | the average |
| `ts.mergeAll(s, options)` | the points of all, as `ts.merge` with a list and the same options |

```cypher
UNWIND [ts.create([1, 2, 3], [10, 11, 12], {unit: 's'}),
        ts.create([1, 3, 4], [100, 110, 120], {unit: 's'})] AS s
RETURN {
  gap: ts.values(ts.sumAll(s)),
  drop: ts.values(ts.sumAll(s, {missing: 'drop'})),
  previous: ts.values(ts.sumAll(s, {missing: 'previous'})),
  skip: ts.values(ts.sumAll(s, {missing: 'skip'})),
  average: ts.values(ts.avgAll(s, {missing: 'skip'}))
}
```
```json
{"average":[55.0,11.0,61.0,120.0],
 "drop":[110.0,122.0],
 "gap":[110.0,null,122.0,null],
 "previous":[110.0,111.0,122.0,132.0],
 "skip":[110.0,11.0,122.0,120.0]}
```

The option `missing` of `ts.sumAll` and `ts.avgAll` says what happens at a time where a series of the group
has no value, be it a gap or no point at all:

| `missing` | Meaning |
|-----------|---------|
| `'gap'` (default) | the result is a gap there, but keeps the time. So a total never leaves out a part of it unseen |
| `'drop'` | only times that all series have are in the result, as with `+`. A gap in one is a gap |
| `'previous'` | the last value of that series goes on, also after its last point. Before its first value the result is a gap |
| `'skip'` | what is there counts: a sum of fewer series, and an average divided by their number |

* **Columns:** `ts.sumAll` and `ts.avgAll` need the same column names in all series, in any order. Choose
  some with `ts.select`. `ts.mergeAll` takes any
* **Order of the columns:** that of the series if all have the same columns in the same order, otherwise by
  name
* **Order of the rows** does not matter, with two exceptions: the last digits of a sum may differ, as
  floats are rounded at each step, and in `ts.mergeAll` the values `'last'` (the default) and `'first'` of
  `duplicates` follow the rows. `WITH s ORDER BY …` before it sets their order
* **Null** instead of the series skips the row. A group without any series gives null. An empty series
  counts as one without a value at any time
* **Options** must be the same in all rows of a group. `timezone` is the zone of the result, and needed if
  the series have different ones
* **`DISTINCT`** counts equal series once. Two stocks with the same prices are equal, so it is seldom right
  for a total
* **Memory:** the aggregates keep a running result, not the series of all rows, except with `DISTINCT`

### Reading a part of a stored time series

`ts.range(entity, key, from, to, options)` gives the points of the series in property `key` of a node or
relationship from the time `from` on and before `to`. It is `ts.slice(entity[key], from, to, options)`,
without reading the points outside the range:

```cypher
CREATE (s:Stock {prices: ts.create([date('2024-01-02'), date('2024-01-03'), date('2024-01-04')], {close: [100, 104, 103]})})
WITH s
RETURN ts.values(ts.range(s, 'prices', date('2024-01-03'), null))
```
```json
[104.0,103.0]
```

* **Persistent storage** reads only the pages with points in the range, so a part of a long series is fast to
  get ([Size and speed](TimeSeries.md#size-and-speed))
* **`ts.slice`** does the same when its first argument is written as a property of a variable:
  `ts.slice(s.prices, $from, $to)`. After `WITH s.prices AS prices`, the whole series has been read
* **Times** and the option `unit` are as in `ts.slice`. Null, or no `to`, leaves a side open
* **Null** as the entity or key, and a property that does not exist, give null
* **Another type** in the property is an error

### Changing stored time series

Two procedures change the series in a property of a node or relationship. Unlike `SET`, they do not
write the whole series, so their cost does not grow with its length
([Size and speed](TimeSeries.md#size-and-speed)).

`ts.append(entity, key, points, options)` adds points, and makes the series if there is none:

```cypher
CREATE (s:Stock {prices: ts.create([date('2024-01-02'), date('2024-01-03')], {close: [100, 104]})})
WITH s
CALL ts.append(s, 'prices', [{time: date('2024-01-03'), close: 105}, {time: date('2024-01-04'), close: 103}])
  YIELD added, replaced
RETURN {added: added, replaced: replaced, close: ts.values(s.prices)}
```
```json
{"added":1,"close":[100.0,105.0,103.0],"replaced":1}
```

* **`points`** is one of these:

  | Points | Example |
  |--------|---------|
  | one row | `{time: date('2024-01-09'), close: 108}` |
  | a list of rows, as in `ts.fromRows` | `[{time: $t1, close: 108}, {time: $t2, close: 109}]` |
  | lists by column, the times with them | `{time: [$t1, $t2], close: [108, 109]}` |
  | a series | `ts.create([$t1, $t2], {close: [108, 109]})` |

* **Options** are those of `ts.fromRows`: `unit`, `timezone`, `duplicates`, `time` and `columns`. A
  series takes none, as it is made already
* **The result** is that of `ts.merge` with the points last. A value replaces the one at its time, and a
  gap does not. Late points go to their place, and new columns are added
* **`added`** counts the points at times that the series did not have, and **`replaced`** those at times
  that it had. A point counts by its time, also if it has only gaps, or the values that were there. Points
  at the same time within `points` are one point, settled by the option `duplicates`
* **Time zone:** dates and local times are read in the zone of the stored series, unless the option
  `timezone` names one. A series, or that option, with another zone than the stored series is an error
* **Null** and an empty list as `points` change nothing, and the counts are 0

`ts.deleteRange(entity, key, from, to, options)` removes the points from the time `from` on and before
`to`. Null leaves a side open:

```cypher
CREATE (s:Stock {prices: ts.create([date('2024-01-02'), date('2024-01-03')], {close: [100, 104]})})
WITH s
CALL ts.deleteRange(s, 'prices', null, date('2024-01-03')) YIELD removed
RETURN {removed: removed, close: ts.values(s.prices)}
```
```json
{"close":[104.0],"removed":1}
```

* **Times** and the option `unit` are as in `ts.slice`. Both times must be given, if only as null
* **All points:** when all go, a series without points remains, with its columns and time zone. To remove the
  property itself, use `REMOVE`
* **No property**, or no points in the range: `removed` is 0, and nothing changes

For both procedures:

* **A null entity** (as after `OPTIONAL MATCH`) changes nothing and gives a row with 0. A null key is an error
* **Another type** in the property is an error
* **Each row** of the query makes a call, which sees what the calls before it did
* **They write** like `SET`: with its rights, constraints and rollback. In the query's statistics, a call that
  changes a series counts as one property set

### Rollups

A rollup is a resampled series that is stored and follows every change of the series that it is made from:

```cypher
CALL ts.createRollup('Stock', 'prices', 'daily', '1d', {timezone: 'Europe/Prague'}) YIELD created
RETURN created
```
```json
true
```

| Procedure | |
|-----------|---|
| `ts.createRollup(label, key, target, period, options?)` | keeps `ts.resample(n[key], period, options)` in property `target` of every node with the label. Yields `created`: false if the same rollup is there already |
| `ts.dropRollup(label, target, options?)` | removes the rollup and the series that it keeps, or with `{keep: true}` leaves them, as properties like any other. Yields `dropped`: false if there is none |
| `ts.rollups()` | lists them: `label`, `key`, `target`, `period`, `options` |

* **Options** are those of [`ts.resample`](#resampling-time-series), but for `partial`: `agg`, `timezone`, `offset`,
  `label` and `closed`. The last period is in the rollup from its first point on
* **When:** at the end of each statement, in its transaction. The next statement sees the new values, and a
  rollback takes them back. Within a statement, `target` still has the old ones
* **What it follows:** all that changes a series, a label or a node: `ts.append` and `ts.deleteRange` (also
  late and corrected points), `SET`, `REMOVE`, `CREATE`, `MERGE` and `DELETE`
* **Cost:** `ts.append` and `ts.deleteRange` compute only the periods with points that changed, unless there
  is a new column. `SET` of the series, a new label and a new rollup compute all
* **`target`** belongs to the rollup. What a query writes there is replaced at the end of the statement.
  A node without a series in `key` has no `target`. `ts.createRollup` fails if a node with the label has the
  property already
* **Several rollups** of one series are fine. Not allowed are two in the same `target`, even for different
  labels, and one made from another
* **Errors:** when a series does not fit, as without a column that `agg` names, the statement that
  writes it fails
* **Relationships** have no rollups
* **Stored as nodes:** each rollup is a node with the label `TsRollup`, so backups and copies have it.
  `MATCH (n)` and counts of all nodes include it, and deleting all nodes deletes the rollups as well. To change
  one, drop it and create it again

### Periods

A period is a string with a whole number and a unit, or a duration with only months, only days or only
a time:

| Unit | | Unit | |
|------|---|------|---|
| `ns`, `us`, `ms`, `s` | nanoseconds to seconds | `w` | weeks, from Monday |
| `m` | **minutes** | `mo` | **months** |
| `h` | hours | `q` | quarters, from January, April, July and October |
| `d` | days | `y` | years |

`ts.bucket(time, period, options)` gives the start of the period that a time is in. It groups rows by
the hour, the week or the month:

```cypher
UNWIND [
  {at: datetime('2024-01-02T09:58:00Z'), price: 100},
  {at: datetime('2024-01-02T10:01:00Z'), price: 104},
  {at: datetime('2024-01-02T10:59:59Z'), price: 106}
] AS t
WITH ts.bucket(t.at, '1h') AS hour, avg(t.price) AS price
RETURN collect({hour: hour, price: price})
```
```json
[{"hour":"2024-01-02T09:00Z","price":100.0},{"hour":"2024-01-02T10:00Z","price":105.0}]
```

| Option | Default | Meaning |
|--------|---------|---------|
| `timezone` | that of the time, or UTC | whose days, months and hours count, as in `'Europe/Prague'` |
| `unit` | none | the unit of integer times: `'s'`, `'ms'`, `'us'` or `'ns'` |
| `offset` | none | a duration or period that moves the start of every bucket |

* **Times** are as in `ts.at`. A date-time with a time zone or an offset is in the buckets of that zone,
  as with `datetime.truncate`, unless there is the option `timezone`. Give the option if the times come
  in different zones
* **Days and longer** follow the calendar. A day may have 23 or 25 hours, and starts at 01:00 where the
  clocks skip midnight
* **Shorter periods** count from midnight. If they do not divide a day, counting starts again at each
  midnight: with `'7h'`, buckets start at 00:00, 07:00, 14:00 and 21:00, and the last has 3 hours.
  Periods of hours have at most 24; longer ones take whole days
* **Several units:** days count from Monday, 5 January 1970, so `'7d'` is the same as `'1w'`. Months and
  years count from January 1970, so `'2mo'` starts in January, March and so on, and `'5mo'` moves on
  from year to year
* **When clocks go back** and an hour comes twice, `'1h'` and shorter periods have buckets for each of
  the two, and longer ones such as `'4h'` have one bucket that is an hour longer. When clocks go
  forward, there is no bucket for a skipped hour, and `'4h'` has one that is an hour shorter
* **`offset`** must be shorter than the period, or than a day for periods shorter than that.
  `ts.bucket(t, '1d', {offset: '17h'})` has days from 17:00 to 17:00, `duration('-P1D')` gives weeks from
  Sunday, and `duration('P3M')` years from April. For `'4h'`, it is the time to count from instead of
  midnight
* **Null** as the time or the period gives null

### Resampling time series

`ts.resample(s, period, options)` gives a series with one point per [period](#periods) that has points,
such as hours of minutes or months of days:

```cypher
WITH ts.create(
  [m IN range(0, 5) | datetime('2024-01-02T09:58Z') + duration({minutes: m})],
  {open: [1, 2, 3, 4, 5, 6], high: [5, 9, 4, 7, 3, 2], low: [1, 0, 2, 3, 1, 1], close: [2, 3, 4, 5, 6, 7], volume: [null, 10, 20, null, 30, 40]}
) AS bars
RETURN {
  hours: ts.resample(bars, '1h'),
  some: ts.last(ts.resample(bars, '1d', {agg: {close: ['min', 'max'], volume: 'avg'}}))
}
```
```json
{"hours":{"$type":"series",
  "times":["2024-01-02T09:00Z","2024-01-02T10:00Z"],
  "columns":{"close":[3.0,7.0],"high":[9.0,7.0],"low":[0.0,1.0],"open":[1.0,3.0],"volume":[10.0,90.0]}},
 "some":{"close_max":7.0,"close_min":2.0,"time":"2024-01-02T00:00Z","volume":25.0}}
```

| Option | Default | Meaning |
|--------|---------|---------|
| `agg` | by name | what to make of the values: the name of an aggregate for all columns, or a map with one per column |
| `timezone` | that of the series | the time zone for the periods, and of the new series |
| `offset` | none | moves the start of every bucket, as in `ts.bucket` |
| `label` | `'start'` | whether points are at the `'start'` or the `'end'` of their bucket |
| `closed` | `'start'` | where a point exactly on a border belongs: to the bucket that has it as its `'start'`, or as its `'end'` |
| `partial` | `true` | `false` leaves out the first and the last bucket if the series does not cover them |

* **Aggregates** are `'first'`, `'last'`, `'min'`, `'max'`, `'sum'`, `'avg'`, `'median'`, `'count'` and
  `'stdev'`. Without `agg`, columns called open, high, low and volume, in any case, get first, max, min
  and sum. All others, close too, get last
* **A map in `agg`** keeps only the columns that it names. A list, as in `{close: ['min', 'max']}` or for
  all columns `['min', 'max']`, makes a column of each: `close_min` and `close_max`
* **Gaps** do not count. A bucket without any value in a column has a gap there, and 0 for `'count'`
* **`'stdev'` and `'median'`** are the same as `stDev(v)` and `percentileCont(v, 0.5)`, so the deviation
  of one value is 0. `'sum'` and `'avg'` carry rounding errors along as `ts.cumSum` does, so their last
  digit can differ from that of `sum(v)` and `avg(v)`
* **Periods without points** give no point. The series has as many points as buckets with points
* **`partial: false`** keeps a bucket only if the first point of the series is not after its start, and
  the last one not before its end. So the last bucket stays only once there is a point at its end or
  later: with bars of a minute from 09:00 to 10:59, the hour from 10:00 is left out. Buckets between
  are never left out, however few points they have
* **Null** as the series or the period gives null. An empty series gives an empty one

`ts.ohlc(s, period, options)` makes bars of single prices, such as trades: columns `open`, `high`, `low`
and `close` with the first, highest, lowest and last price of each period, and `volume` with the sum
of the volumes:

```cypher
WITH ts.create(
  [m IN [1, 20, 59, 61] | datetime('2024-01-02T09:00Z') + duration({minutes: m})],
  {price: [100, 104, 103, 105], volume: [5, 1, 2, 4]}
) AS trades
RETURN ts.toRows(ts.ohlc(trades, '1h'))
```
```json
[{"close":103.0,"high":104.0,"low":100.0,"open":100.0,"time":"2024-01-02T09:00Z","volume":8.0},
 {"close":105.0,"high":105.0,"low":105.0,"open":105.0,"time":"2024-01-02T10:00Z","volume":4.0}]
```

* **Option `price`** names the column with the prices. Without it, that is the one called price, or
  else the only one besides the volumes
* **Option `volume`** names the column with the volumes. Without it, that is the one called volume. If
  there is none, the bars have no volume
* **Names** in any case are found: Price is price. If several columns could be meant, that is an error,
  and the option must name one
* **Other options** are those of `ts.resample`, except `agg`, and so are the periods. A period with
  points but no price has gaps for the prices, and still its volume

### Regular steps

`ts.asFreq(s, period, options)` gives a series a point at every step of a [period](#periods), from the first
point to the last. The new points are gaps, or what `fill` makes of them:

```cypher
WITH ts.create([date('2024-01-03'), date('2024-01-04'), date('2024-01-05'), date('2024-01-08')], {close: [104, 103, 105, 110]}) AS s
RETURN {
  days: ts.toRows(ts.tail(ts.asFreq(s, '1d'), 4)),
  carried: ts.values(ts.asFreq(s, '1d', {fill: 'previous', limit: 1})),
  week: ts.values(ts.asFreq(s, '1d', {from: date('2024-01-02'), to: date('2024-01-10')})),
  period: ts.inferPeriod(s)
}
```
```json
{"carried":[104.0,103.0,105.0,105.0,null,110.0],
 "days":[{"close":105.0,"time":"2024-01-05T00:00Z"},
         {"close":null,"time":"2024-01-06T00:00Z"},
         {"close":null,"time":"2024-01-07T00:00Z"},
         {"close":110.0,"time":"2024-01-08T00:00Z"}],
 "period":"1d",
 "week":[null,104.0,103.0,105.0,null,null,110.0,null]}
```

| Option | Default | Meaning |
|--------|---------|---------|
| `fill` | gaps | what new points get: `'previous'`, `'next'`, `'linear'` or a number, as in `ts.fill` |
| `limit` | none | the most new points in a row to fill, as in `ts.fill` |
| `from` | the first point | adds the steps from this time on |
| `to` | the last point | adds the steps before this time |
| `timezone` | that of the series | the time zone for the periods, and of the new series |
| `offset` | see below | moves the start of every period, as in `ts.bucket` |
| `unit` | none | the unit of `from` and `to` if they are integers: `'s'`, `'ms'`, `'us'` or `'ns'` |

* **Steps** are where `ts.resample` has the starts of its periods, with the same time zone and offset. So
  they follow the calendar over changes of the clocks, ends of months and leap years
* **Other starts:** if the points are not there, but all at the same place in their period, that is where the
  steps are: daily points at 16:00 get steps at 16:00, and months counted from their last day get steps on
  last days. `ts.resample` needs the option `offset` for the same periods. With `offset` here too, only
  that one is tried
* **A point between the steps** is an error, so that none is lost. `ts.resample` with the same period makes
  one point of each period first, and tells how
* **`fill`** is for new points only, as in `ts.join`: gaps that points of the series have stay, and one next
  to new points counts as the value there. `ts.fill(ts.asFreq(s, '1d'), 'previous')` fills both
* **`from` and `to`** only add steps. They never remove points, which `ts.slice` does. New points before the
  first one have no value before them, so only `'next'` or a number fills them. An empty series with
  both gets all steps between, and stays empty otherwise
* **Back again:** `ts.resample` to the longer period gives back the values of a series after `ts.asFreq` to a
  shorter one that fits into it, such as `'1h'` into `'1d'`, if the points are at the usual starts of the
  longer one. This is so with the aggregates
  `'first'`, `'last'`, `'min'`, `'max'`, `'sum'`, `'avg'` and `'median'` without `fill`; `'first'`, `'last'`,
  `'min'`, `'max'` and `'median'` with `'previous'` (`'avg'` up to the last digit); `'first'` with
  `'linear'`, and with `'next'` or a number if the series has no gaps. Longer periods that the series did
  not have are then points too, as in `ts.asFreq` with the longer period
* **Size:** more than 100 million steps are an error, before any is made
* **Null** as the series or the period gives null

`ts.inferPeriod(s)` gives the period of a series as a string, such as `'5m'`, `'1d'` or `'1mo'`, which these
functions take, or null if there is none:

* **The period** is one at whose steps all points are, as `ts.asFreq` finds them, and more than half of the
  points must be one step after the one before. The longest unit comes first: `'1mo'`, not `'31d'`
* **Missing points** do not matter as long as they are fewer than that. So prices on working days have the
  period `'1d'`, and `ts.asFreq(s, ts.inferPeriod(s))` adds the weekends
* **Without missing points,** that changes nothing
* **No period:** fewer than three points, or times without a pattern. Also steps that the calendar does not
  have: the 30th of each month, as February has none, and `'7h'` going on over midnight, where
  [periods](#periods) start again

### Rolling windows

`ts.rolling(s, window, agg, options)` gives an aggregate over a window that ends at each point, such as
a moving average. It has a point at the same time as every point of `s`, so `ts.join` puts both side
by side:

```cypher
WITH ts.create(
  [date('2024-01-02'), date('2024-01-03'), date('2024-01-04'), date('2024-01-05')],
  {close: [100, 104, 103, 108]}
) AS prices
RETURN ts.toRows(ts.join([prices, ts.rolling(prices, 3, 'avg')], {prefixes: ['', 'avg_']}))
```
```json
[{"avg_close":null,"close":100.0,"time":"2024-01-02T00:00Z"},
 {"avg_close":null,"close":104.0,"time":"2024-01-03T00:00Z"},
 {"avg_close":102.33333333333333,"close":103.0,"time":"2024-01-04T00:00Z"},
 {"avg_close":105.0,"close":108.0,"time":"2024-01-05T00:00Z"}]
```

`ts.expanding(s, agg, options)` takes all points up to and including each one, as for the highest price
so far:

```cypher
WITH ts.create([1, 2, 3], {close: [100, 104, 103]}, {unit: 's'}) AS prices
RETURN {
  highest: ts.values(ts.expanding(prices, 'max')),
  two_seconds: ts.last(ts.rolling(prices, '2s', ['min', 'max']))
}
```
```json
{"highest":[100.0,104.0,104.0],
 "two_seconds":{"close_max":104.0,"close_min":103.0,"time":"1970-01-01T00:00:03Z"}}
```

* **A number as the window** counts points, the one it ends at included, whether they have values or
  gaps
* **A string or a duration as the window** is a time, such as `'1h'`, `'20d'` or `duration('P1M')`. The
  window has the points later than that long before, so `'1h'` at 10:00 starts after 09:00 and
  includes 10:00. Days and months follow the calendar in the time zone of the series, or UTC: a day
  before 12:00 is 12:00, also if the clocks changed between. Windows never go back to points that
  one before has left
* **Ends of months:** from the last day of a month, a window of months (or quarters, or years) goes back to a
  last day: at 30 April, `'1mo'` starts after 31 March, not after 30 March. So it has the days of April, or
  one point of a series on last days, and `'3mo'` has three. From other days, and with days or a time in the
  window as in `duration('P1M1D')`, months go back to the same day
* **`agg`** is the name of an aggregate, a list of them or a map with those of each column, as in
  [`ts.resample`](#resampling-time-series), and gives columns of the same names. It must be given
* **Option `minPoints`** is the fewest values that a window needs, or else the result is a gap. Gaps
  are not values. It is the number of points for a window of points, and 1 for a window of time and
  for `ts.expanding`. `'count'` always tells how many values there are, also below that
* **Precision:** the results are those of `ts.resample` for the same values. For `'sum'`, `'avg'` and
  `'stdev'` the last digits can differ. A value that has left the window has no effect at all, however
  large it was, and equal values have a deviation of exactly 0
* **Speed:** a point takes the same time however long the window is, except for `'median'`, where it
  grows slowly
* **Null** as the series or the window gives null

### Comparing periods

`ts.periodToDate(s, period, options)` gives at each point the bar of its [period](#periods) so far, such as the
highest price since the start of the year. `ts.samePeriod(s, period, options)` gives at each point the values
one period earlier, such as at the same time a year before:

```cypher
WITH ts.create(
  [date('2023-01-31'), date('2023-02-28'), date('2024-01-31'), date('2024-02-29')],
  {close: [100, 110, 130, 121], volume: [5, 7, 6, 8]}
) AS s
WITH s, ts.select(s, 'close') AS close
RETURN {
  so_far: ts.last(ts.periodToDate(s, '1y', {agg: {close: ['first', 'max'], volume: 'sum'}})),
  since_january: ts.values(ts.round(close / ts.periodToDate(close, '1y', {agg: 'first'}) - 1, 3)),
  year_before: ts.values(ts.samePeriod(close, '1y')),
  since_year_before: ts.values(ts.round(close / ts.samePeriod(close, '1y') - 1, 3))
}
```
```json
{"since_january":[0.0,0.1,0.0,-0.069],
 "since_year_before":[null,null,0.3,0.1],
 "so_far":{"close_first":130.0,"close_max":130.0,"time":"2024-02-29T00:00Z","volume":14.0},
 "year_before":[null,null,100.0,110.0]}
```

Both have a point at the same time as every point of `s`, so arithmetic and `ts.join` match them.

`ts.periodToDate`:

* **The result** at a point is an aggregate over the points from the start of its period up to and including
  it, not the change since then, which the example shows. At the last point of each period, it is what
  [`ts.resample`](#resampling-time-series) makes of the whole period, up to the last digit of sums
* **Options** `agg`, `timezone`, `offset` and `closed` are those of `ts.resample`, and so are the periods and the
  names of columns. Without `agg`, open, high, low and volume get first, max, min and sum, and all other columns
  last, which is their own value or the one before a gap
* **Gaps** do not count. Before the first value of a period, the result is a gap, and 0 for `'count'`
* **The value before the period** has no part in it. For the change since the last price of the year before,
  resample to years with `'last'`

`ts.samePeriod`:

* **The time** is that of the point minus the period, as with a `duration`: in the time zone of the series, 12:00
  goes back to 12:00 also if the clocks changed between, 29 February to 28 February a year before, and
  29, 30 and 31 March to the last day of February. 30 April goes back to 30 March, not to the last day. So
  for months on their last days, use a series with points at the starts of months, which `ts.resample` makes
* **The period** may be any that is longer than zero, also a mix such as `duration('P1M1D')`
* **Without a point** at exactly that time, the values are gaps. Option `tolerance`, such as `'5d'`, takes the
  last point before it instead, if it is no more than that older. That helps with days without trading
* **Gaps** of the point found stay gaps
* **Option `timezone`** is the time zone for the period, and of the new series

**Null** as the series or the period gives null. An empty series gives an empty one.

## Not supported

What is missing fails rather than giving a wrong result. Features graphbuff knows about
fail with an `Unsupported` error (HTTP `400`, `"code":"Unsupported"`); syntax it does not
know yet, mostly from Neo4j 5 and GQL, fails as a `SyntaxError` at the first word it does not
recognise. Where there is another way to write it, it is given.

**Clauses and patterns** (syntax errors):

| Missing | Instead |
|---------|---------|
| Quantified path patterns: `(a)-[:R]->{1,3}(b)`, `((a)-[:R]->(b)){1,2}`, `-[:R]->+` | variable-length relationships: `(a)-[:R*1..3]->(b)` |
| `SHORTEST k`, `ALL SHORTEST`, `ANY` path selectors | `shortestPath(…)`, `allShortestPaths(…)` |
| Match modes: `DIFFERENT RELATIONSHIPS`, `REPEATABLE ELEMENTS` | relationships are never repeated within a match, as in `DIFFERENT RELATIONSHIPS` |
| GQL clauses: `FINISH`, `FILTER`, `LET`, `WHEN … THEN`, `NEXT`, standalone `ORDER BY` / `OFFSET` | `WITH … WHERE`, `WITH x AS y`, `CASE`, `SKIP` |
| Dynamic labels and types: `n:$(expr)`, `[:$(expr)]` | none yet |
| Type predicates: `x IS :: STRING` | `valueType(x) = 'STRING NOT NULL'` |
| `USE graph.byName(…)` | `USE name` |
| `SEARCH` on a full-text index (`Unsupported`) | `db.index.fulltext.queryNodes` / `queryRelationships` |

**Schema:**

| Missing | Error |
|---------|-------|
| Property type constraints on `MAP`, `NODE`, `PATH`, `ANY` or nullable list elements (`LIST<INTEGER>`) | syntax error: properties cannot hold them, and lists of properties hold no nulls |
| Quantization of vector indexes, vector indexes on several labels, the `VECTOR` value type and `vector()` | vectors are lists of numbers; approximate search is `vector.hnsw.enabled` ([Vector search](Vectors.md)) |
| Full-text ranges, regular expressions and phrase slop (`[a TO b]`, `/re/`, `"a b"~2`) | `Unsupported` |
| Index or constraint settings graphbuff does not know | `Unsupported` |

**Expressions and procedures:**

| Missing | Instead |
|---------|---------|
| `trim(BOTH \| LEADING \| TRAILING 'x' FROM s)` (syntax error) | `btrim(s, 'x')`, `ltrim(s, 'x')`, `rtrim(s, 'x')` |
| Regular expressions with lookaround, atomic groups, backreferences, possessive quantifiers or nested classes (`RuntimeError`) | rewrite without them |
| Write procedures that create or delete nodes and relationships (a procedure's context sets properties and labels only) | `CREATE` / `DELETE` around the call |
| `apoc.*` beyond the functions listed above (`Unsupported`) | the built-in functions |
| `LOAD CSV` from URLs not allowed by `storage.load_csv_urls`, or other than `file:`, `http:` and `https:` | download the file into the import directory |
| Two result columns with the same name (`RETURN 1 AS a, 2 AS a`, `SemanticError`) | distinct names |

**`CALL { … } IN TRANSACTIONS`** (`Unsupported`): inside a `UNION`, under `PROFILE`, and
`ON ERROR RETRY`.

**Administration:**

| Missing | Error |
|---------|-------|
| `SHOW PRIVILEGES`, `SHOW FUNCTIONS EXECUTABLE`, `SHOW ALIASES … YIELD` | `Unsupported` |
| `ALTER DATABASE` other than `SET ACCESS`, remote aliases (`AT 'url'`), composite databases, `TOPOLOGY` | `Unsupported` |
| `CREATE ROLE`, `DENY`, privileges (`GRANT TRAVERSE …`): roles are the fixed `reader`, `editor` and `admin` | syntax error |
| Account options: `SET HOME DATABASE`, `SET STATUS SUSPENDED`, `SET ENCRYPTED PASSWORD`, `SET AUTH`, `CHANGE REQUIRED`, `SHOW ROLES WITH USERS` | `Unsupported` |
| User and role commands, `SHOW` / `TERMINATE TRANSACTIONS`, `SHOW` / `TERMINATE CONNECTIONS`, `SHOW CONNECTION HISTORY`, `SHOW LOCKS`, `SHOW SETTINGS` in the embedded engine | `Unsupported`: they need `graphbuff-server` |
