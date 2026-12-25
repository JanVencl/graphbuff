# Changelog

Notable changes per release. Releases are also tagged (`vX.Y.Z`); the tag messages carry
the same notes.

## Unreleased

### Added

- **Time series:** a value with many points in time order and named columns of numbers, kept in a
  property of a node or relationship. The new guide [Time series](docs/TimeSeries.md) shows how to use
  them, also how to move prices kept as JSON text, and
  [Supported Cypher](docs/Cypher.md#creating-time-series) lists every function and option:
  - **Making one:** `ts.create` from lists, `ts.fromRows` from maps, `ts.fromJson` from JSON text, and the
    aggregate `ts.collect` from the rows of each group, with far less memory than
    `ts.fromRows(collect({…}))`. `ts.toJson` writes JSON text again.
  - **Reading:** `ts.at` (at a time, or the point before, after or nearest, or a value on the line
    between two), `ts.first`, `ts.last`, `ts.toRows`, `ts.times`, `ts.values`, `ts.columns`, `ts.info`, and
    `size` for the number of points.
  - **Parts and columns:** `ts.slice`, `ts.tail`, `ts.filter`, `ts.select`, `ts.drop`, `ts.rename`, and
    `ts.shift`, which moves values by points or times by a duration.
  - **Gaps:** `ts.fill`, `ts.dropGaps`, and `ts.gaps`, which finds where whole points are missing.
  - **Changes and totals:** `ts.diff`, `ts.pctChange`, `ts.logReturn`, `ts.cumSum`, `ts.cumProd`,
    `ts.cumMax`, `ts.cumMin`.
  - **Periods** such as `'5m'`, `'1d'` and `'1mo'`, which follow the calendar of a time zone:
    `ts.resample` makes one point of each, `ts.ohlc` bars of prices, and `ts.bucket` groups rows by them.
  - **Regular steps:** `ts.asFreq` adds the points that are missing in every hour, day or month, with gaps or
    filled, and `ts.inferPeriod` finds the period of a series.
  - **Windows:** `ts.rolling` gives moving averages and other aggregates over the last points or time, and
    `ts.expanding` over all so far. The time per point does not grow with the window, except a little
    for the median.
  - **Comparing periods:** `ts.periodToDate` gives the highest price since the start of the year, and other
    aggregates over each period so far. `ts.samePeriod` gives the values at the same time a period before.
  - **Correlation:** `algo.correlate` finds the pairs of nodes whose series move together, by their changes
    rather than their values, over a window and by the day or another period. `algo.correlate.write` keeps one
    relationship per pair up to date, for `algo.louvain` and others.
  - **Arithmetic:** `+`, `-`, `*`, `/`, `%` and `^` between a series and a number or another series, as in
    `s.prices * 1.1` or `a - b`, and `ts.abs`, `ts.log`, `ts.round` and `ts.clip`.
  - **Several series:** `ts.merge` puts their points into one, and `ts.join` puts their columns side by
    side.
  - **Nearest points:** `ts.asof` puts beside each point the last one of another series before it, such as the
    quote before a trade, or the next or nearest one, with a limit on how old it may be.
  - **The series of many rows:** the aggregates `ts.sumAll`, `ts.avgAll` and `ts.mergeAll` make one series of
    each group, such as the value of a portfolio day by day, without holding all of them. Where a series has
    no value, a total is a gap unless the option `missing` says otherwise.
  - **Changing a stored series:** the procedures `ts.append` (adds and corrects points) and
    `ts.deleteRange` (removes those between two times) do not write the whole series, so their cost does
    not grow with its length. Adding a point to a million takes 0.05 ms in hybrid storage and 0.3 ms
    in persistent, without waiting for the disk, instead of 85 ms and more with `SET`.
  - **Rollups:** `ts.createRollup('Stock', 'prices', 'daily', '1d')` keeps a resampled series on each node,
    which follows every change of the first one. A new point computes only its own period again.
    `ts.rollups` lists them, and `ts.dropRollup` removes one.
  - **Reading a part of a stored series:** `ts.range` gives the points between two times, and persistent
    storage reads only the pages that have some of them: 100 points out of a million in 0.1 ms instead
    of 36 ms. `ts.slice` of a property does the same.
- **Time series outside Cypher functions:**
  - They can be compared with `=`, sorted and checked by constraints. `valueType` gives `SERIES NOT NULL`.
    Property indexes skip them, so a search for one scans.
  - HTTP and Bolt return their times and columns. Over MCP series of more than 16 values are shown as
    summaries, and in the tables of `graphbuff-cli` all are; its `plain`, `csv` and `json` output keeps every
    point. See [MCP](docs/MCP.md) and [Command-line client](docs/CLI.md).
  - `get_schema` of [MCP](docs/MCP.md) tells agents which columns the series in a property have, from when to
    when they go and how far apart their points are, and its instructions say how to read them. Rust programs
    find the same in `PropertySchema::series`. Neither this nor `db.schema.nodeTypeProperties()` reads the
    points of long series in persistent storage, except for a few pages.
  - They are stored compressed: one-minute prices with two decimals (open, high, low, close, volume)
    take about 9 bytes per point instead of 48. Series stored uncompressed by earlier development builds are still read. See
    [Storage modes](docs/Storage.md#time-series).
  - A query's timeout, cancelling and memory limit hold during every long step on them, from sorting
    and compressing to writing results.
  - In Rust: `Value::Series` and `ResultValue::Series` hold a `Series`, made with `SeriesBuilder` point by
    point or from whole columns, and passed as a parameter. `Series` has methods for what the
    functions do, such as `filter`, `merge`, `resample` and `rolling`.
- **Long time series in persistent storage** (over 4 KB compressed) are kept in a file of their own,
  `series.db`. Reading another property of the node no longer reads them. `check` finds damaged pages
  and names the node or relationship and the property.
- **For Rust programs,** with a cost that does not grow with the series (see
  [Storage modes](docs/Storage.md#time-series)):
  - `GraphStore::append_series` adds points to a series in a property. Hybrid storage logs the new
    points only, and persistent storage changes a few pages. It returns how many points were added
    and replaced.
  - `GraphStore::delete_series_range` removes the points between two times. Hybrid storage logs the
    times only, and persistent storage frees the pages between them.
  - `GraphStore::series_range` gives the points between two times. Persistent storage reads only the
    pages that have some of them.
  - `GraphStore::outlines` gives the properties of a node or relationship, series without their points, and
    `GraphStore::series_excerpt` some points of a series. Persistent storage reads at most two pages of it.
- **Upgrading hybrid and persistent databases:** both have a new format, 10 and 13. Databases of version
  0.7.1 (formats 9 and 12) are converted when they are opened, safely against a crash. There is no
  way back: older versions refuse the converted files (their message
  says that an *older* version wrote them). Make a backup first if you may want to return.
- Persistent storage writes only the changed parts of a long property to the log, such as the end of a
  text that got longer.
- `tsbench` (example) compares prices kept as a series, as lists and as JSON text: time to write,
  extend and read them, and size on disk. See
  [Size and speed](docs/TimeSeries.md#size-and-speed).
- The timeout, cancelling and memory limit of a query also hold while long lists in results are
  written.
- Env `GRAPHBUFF_MCP_BIND` overrides `mcp.bind`, so a container turns on the MCP endpoint
  without a config file of its own: `docker run -e GRAPHBUFF_MCP_BIND=0.0.0.0:7476 -p
  127.0.0.1:7476:7476 …`. Empty, it leaves the file's setting. See [MCP](docs/MCP.md).
- `server.max_request_mb` (default 16) sets the largest HTTP request body or Bolt message
  (a query with its parameters). A larger one is refused with 413 over HTTP and
  `a message is larger than … bytes` over Bolt, as before at 16 MiB.
- `nodeLabels` for the graph algorithms (`algo.pageRank`, `algo.wcc`,
  `algo.triangleCount`, `algo.bfs`): a label or a list of labels (`'*'` or an empty list:
  all, the default). The algorithm runs on the subgraph induced by the nodes with at least
  one of them, and `algo.bfs` leaves out sources outside it. The subgraph is an export of
  its own (`Csr::induced`), so the CPU and GPU kernels run on it unchanged; the last few
  label sets keep theirs with the full export. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `consecutiveIds` for `algo.wcc`: with `true`, `componentId` is 0, 1, 2, … in the order
  of each component's smallest node id, instead of that id.
- `seedProperty` for `algo.wcc`, `algo.wcc.stats` and `algo.wcc.write`: integer seeds
  from 0 up name the starting components, so ids written by one run stay stable in the
  next. A component takes its smallest seed (nodes with the same seed are in one
  component); one without a seed takes the largest seed + 1 + its smallest node id. A
  seed that is not an integer fails the call, naming the node and the property, and
  `consecutiveIds: true` cannot be combined with it. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.k1coloring` (`node, color`): a distance-1 colouring as an undirected simple graph,
  colours 0, 1, 2, … that no two neighbours share and at most one more than the highest
  degree. Nodes take the smallest free colour in priority order: more neighbours first,
  then a higher draw from a generator seeded with `randomSeed` (default 0, any integer),
  then a smaller id; the result is the same on any number of threads. In Rust:
  `Kernels::k1_coloring` over an `UndirectedGraph` (now exported, as is `RelWeights`), on
  the GPU with the GPU backend (below); the undirected view is kept with the export for the
  last few relationship type sets. See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.modularity` (`communityId, modularity`) and `algo.conductance`
  (`community, conductance`) score the communities a node property assigns, as an
  undirected graph: one row per community id, ascending. `communityProperty` (required)
  names the property: an integer from 0 up is a community; a node with a negative value,
  `null` or none is in no community, though its relationships still count, and any other
  value fails the call. `modularity` is a community's share `L/m - (d/2m)^2` of the
  modularity (the rows add up to it), `conductance` the share of its nodes' weighted
  degree that leaves it (`null` if that is 0). Each relationship weighs 1, or the value of
  `relationshipWeightProperty`; parallel ones add up, and a self-loop counts once inside
  its community and twice in its node's degree. In Rust: `CommunityWeights` over an
  `UndirectedGraph`; weighted views are kept with the export like unweighted ones. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.localClusteringCoefficient` (`node, localClusteringCoefficient`): per node
  `2T / (d(d-1))`, with `T` its triangles (as `algo.triangleCount`) and `d` its number of
  distinct neighbours; 0 when `d` is below 2. Like `algo.triangleCount` it counts on the
  simple undirected graph: direction is ignored, parallel and two-way relationships count
  once, self-loops not at all. Takes `nodeLabels` and `relationshipTypes`; on the GPU
  backend the triangles are counted there, with the same result. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.kcore` (`node, coreValue`): per node the largest `k` such that it is in the
  k-core, the largest subgraph in which every node has at least `k` neighbours; 0 for a
  node without neighbours. Neighbours are counted in the simple undirected graph, as for
  `algo.triangleCount`: direction is ignored, parallel and two-way relationships count
  once, self-loops not at all. `coreValue` is an integer (Neo4j GDS yields a float). Takes
  `nodeLabels` and `relationshipTypes`. In Rust: `Kernels::k_core` over an
  `UndirectedGraph`, by bucket peeling in linear time (by h-index iteration with the GPU
  backend, below). See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.scc` (`node, componentId`): strongly connected components of the directed graph
  over the chosen relationship types, two nodes together when each reaches the other. A
  node on no cycle is a component of its own. `componentId` is the smallest node id in the
  component, or with `consecutiveIds: true` 0, 1, 2, … in that order, as for `algo.wcc`.
  `orientation` `NATURAL` (default) and `REVERSE` give the same components, `UNDIRECTED`
  the weakly connected ones. Takes `nodeLabels` and `relationshipTypes`. In Rust:
  `Kernels::scc`, Tarjan's algorithm with an explicit stack (no recursion, so long paths
  do not overflow the stack). The GPU backend uses forward–backward colouring with
  trimming, with the same result; after 1,024 sweeps (`SCC_SWEEPS`, a long path) the CPU
  finds the components of the nodes left. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms) and
  [GPU kernels](docs/Kernels.md#gpu-kernels).
- `algo.labelPropagation` (`node, communityId`): communities by label propagation over
  the undirected graph, weighted by `relationshipWeightProperty` or not. Every node starts
  with a label of its own, or with `seedProperty` one per seed value. The graph is
  coloured once as by `algo.k1coloring` (seed 0), and each iteration updates colour 0,
  1, 2, … in turn, the nodes of one colour together: a node takes the label with the
  largest summed weight among its neighbours, on a tie its own if tied, else the tied
  label the node ranks highest: each node ranks the labels in an order of its own, drawn
  from `randomSeed` (default 0, any integer). It stops when an iteration changes nothing
  or after `maxIterations` (10). The result is
  the same on every run and any number of threads. `communityId` is the smallest node id
  in the community, or with `consecutiveIds: true` 0, 1, 2, … in that order; seed values
  are not kept as ids, unlike Neo4j GDS. Takes `nodeLabels` and `relationshipTypes`. In
  Rust: `Kernels::label_propagation_step`, one iteration over an `UndirectedGraph`, the
  colour classes from `color_classes` and the seed (`kernels::tie_rank` gives the ranks),
  on the GPU with the GPU backend (below). See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.louvain` (`node, communityId, intermediateCommunityIds`): communities by the
  Louvain method over the undirected graph, weighted by `relationshipWeightProperty` or
  not. Every node starts alone, or with `seedProperty` one community per seed value. A
  pass moves the nodes by the colours of a k1 colouring (seed 0): every node of a colour
  picks, from the state before the colour, the community it has weight to with the
  largest modularity gain at resolution `gamma` (1.0), on a tie the smallest, if that
  beats staying; then the picks apply in node order, each if it still beats staying.
  Passes stop when one moves nothing, gains less than `tolerance` (0.0001) or
  after `maxIterations` (10). The communities then become the nodes of the next level,
  until a level merges nothing or after `maxLevels` (10). Modularity is that of
  `algo.modularity`. The result is the same on every run and any number of threads.
  `communityId` is the smallest node id in the community, or with `consecutiveIds: true`
  0, 1, 2, … in that order; with `includeIntermediateCommunities: true`,
  `intermediateCommunityIds` lists each level's community the same way (the two cannot be
  combined). Takes `nodeLabels` and `relationshipTypes`. In Rust:
  `Kernels::louvain_local_moving` (one level's passes over the colour classes of
  `louvain::move_classes`) and `Kernels::aggregate_communities`, with `louvain::louvain`
  running the levels; with the GPU backend, the colouring and local moving can run on the
  GPU (below). See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.leiden` (`node, communityId, intermediateCommunityIds`): communities by the Leiden
  method, every one connected. Each level runs `algo.louvain`'s local moving, then refines
  each community: nodes in order, while alone and well connected to it, join a
  well-connected refined community of it with gain at least 0, drawn with probability
  ∝ `exp(gain / theta)` (`theta` 0.01) from a generator seeded with `randomSeed` (0) plus
  the level. The refined communities become the nodes of the next level, starting together
  by community, until a level's refinement merges nothing or after `maxLevels` (10). The
  other settings, ids and intermediate communities are those of `algo.louvain`. The same
  seed gives the same result, on any number of threads; unlike GDS, the seed defaults to 0.
  In Rust: `Kernels::leiden_refinement`, with `leiden::leiden` running the levels on the
  level loop of `louvain::louvain` (both return `Levels`); the refinement runs on the CPU
  with the GPU backend too. See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `.stats` and `.write` forms of the per-node graph algorithms (`algo.wcc`, `algo.scc`,
  `algo.labelPropagation`, `algo.louvain`, `algo.leiden`, `algo.k1coloring`, `algo.kcore`,
  `algo.triangleCount`, `algo.localClusteringCoefficient`, `algo.pageRank`), with the
  columns of Neo4j GDS's `gds.<name>.stats` and `.write` except `preProcessingMillis`,
  `postProcessingMillis` and `configuration`. `algo.<name>.stats(config)` runs the
  algorithm without changing anything and yields one row: counts, `ranIterations` /
  `ranLevels`, `didConverge`, modularities and the like, distribution maps (`min`, `max`,
  `mean`, `p50` … `p999`, and `stdDev` for scores; nearest-rank percentiles), and
  `computeMillis`. `algo.<name>.write(config)` also sets node property `writeProperty`
  (required) of every node the algorithm covered to its result, and adds `writeMillis` and
  `nodePropertiesWritten`. It is a write procedure: it needs write access, and the values
  are written when the call returns, visible later in the same transaction. Until the
  transaction has changed something, a write procedure reads the committed state's cached
  export (and the database's kernels) rather than building one per call. The stream
  forms are unchanged. In Rust: `Kernels::page_rank` also returns whether it converged,
  and `Levels` has `converged`. See
  [Stats and write forms](docs/Kernels.md#stats-and-write-forms).
- `algo.kmeans` (`node, communityId, distanceFromCentroid, silhouette`), with `.stats`
  (`communityDistribution, centroids, averageDistanceToCentroid, averageSilhouette`) and
  `.write` (`communityId`): k-means clusters of the vectors in `nodeProperty`, by Lloyd's
  method from `'uniform'` or `'kmeans++'` starts or `seedCentroids`, with `'EUCLIDEAN'` or
  `'COSINE'` (spherical) `similarity`. It runs `maxIterations` (10) or until at most
  `deltaThreshold` (0.05) of the nodes change cluster; of `numberOfRestarts` runs the one
  with the smallest total distance wins. An empty cluster takes the node farthest from its
  centroid. `silhouette` is computed exactly with `computeSilhouette`. Ids are the smallest
  node id per cluster, or 0, 1, 2, … with `consecutiveIds`; `randomSeed` defaults to 0.
  Vectors come from a vector index on the property with the same similarity where one
  keeps them, with the same result as from the property. The same result on any number of
  threads. In Rust: `Kernels::kmeans_assign` (one call per iteration, on the GPU with the
  GPU backend, below) and `graphbuff_ann::kmeans`, which PLAID now trains its codebooks with,
  unchanged. See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- The GPU backend (`WgpuKernels`) runs `Kernels::k1_coloring`, `Kernels::k_core`,
  `Kernels::label_propagation_step` and `Kernels::kmeans_assign` on the GPU, with the
  CPU's results exactly, above the same size threshold as the other kernels:
  * colouring by the CPU's Jones–Plassmann rounds, with priorities computed on the CPU;
  * core values by h-index iteration from the degrees, which converges to the core
    values; after 1,024 sweeps without convergence (a long path), the CPU's peeling;
  * label propagation when the weights are whole multiples of one power of two with
    each node's total below 2^32 units, so that sums are exact (every unweighted view and
    whole-number weights; others run on the CPU). Rows of up to 64 entries
    (`LP_NARROW`) vote an invocation each, rows of up to 1,024 (`LP_ROW`) a workgroup
    each, and longer rows on the CPU;
  * k-means assignment in `f32`, with each vector whose best and second-best centroids
    are within a proven error bound of each other assigned again on the CPU. Distances,
    centroid updates and silhouettes stay on the CPU, as does assignment to fewer than 16
    centroids (Euclidean) or 48 (cosine) (`KMEANS_MIN_CENTROIDS`), where the CPU is
    faster.

  `gpubench` has rows for the four kernels. `UndirectedGraph` has an `id` (the GPU backend
  keeps the last two views on the device) and `offsets`, `targets` and `all_weights`. See
  [GPU kernels](docs/Kernels.md#gpu-kernels).
- `communitybench` (example) scores `algo.louvain`, `algo.leiden` and
  `algo.labelPropagation`, with `algo.wcc` as a baseline, against ground-truth
  communities: the number of communities, modularity, NMI and the time of each call, as a
  table or with `--json`. The graphs are a seeded LFR sweep over `mu`, or a SNAP edge list
  and community file given by path (`--snap`), loaded through the bulk import. `csrbench`
  has rows for `algo.wcc.stats` and `algo.wcc.write`, `gpubench` one for
  `algo.k1coloring`. See [Community detection quality](docs/Kernels.md#community-detection-quality).
- `algo.knn` (`node1, node2, similarity`), with `.stats` (`nodesCompared,
  nodePairsConsidered, similarityPairs, similarityDistribution`) and `.write`: the exact
  k-nearest-neighbour graph of the vectors in `nodeProperty`. Each node gets the `topK`
  (10) other nodes of highest similarity at least `similarityCutoff` (0), highest first,
  the smaller node id first on a tie. `similarity` is `'COSINE'` (the default) or
  `'EUCLIDEAN'`, scored as the vector indexes score: `(1 + cos) / 2` or `1 / (1 + d²)`.
  Vectors are read and checked as for `algo.kmeans`, from a vector index where one keeps
  them. The same result on any number of threads, and on the GPU backend, which scores
  batches of nodes against all in one dispatch (`Kernels::vector_scores_of_rows`, new)
  and the CPU scores again those near each node's cut: 2.7x the CPU on 20,000 vectors of
  16 dimensions on an RX 5700 XT. In Rust: `graphbuff_ann::knn::top_k`; `gpubench` has a row for it. See
  [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.knn.write` is the first algorithm to write relationships: one per neighbour, of
  type `writeRelationshipType`, with the similarity in `writeProperty`. As with the other
  write forms, they are created when the call returns, later statements of the
  transaction see them, and a rollback undoes them. Write procedures can create
  relationships through `ProcedureContext::create_relationship`.
- `algo.sllpa` (`node, communityIds`), with `.stats` (`communityCount, ranIterations,
  overlappingNodeCount, communityDistribution`) and `.write` (the list `communityIds`):
  overlapping communities by speaker–listener label propagation over the undirected
  graph, weighted by `relationshipWeightProperty` or not, as Neo4j GDS's `gds.sllpa`.
  Every node remembers its own label; in each of `maxIterations` (20) iterations every
  node speaks a label drawn from its memory to all its neighbours and remembers the label
  heard with the most weight, a tie drawn. A node keeps the labels of at least
  `minAssociationStrength` (0.2) of its memory, and at least its most frequent one. All
  draws come from SplitMix64 streams per node and iteration of `randomSeed` (0, any
  integer), so the result is the same on every run and any number of threads. A
  community's id is the node id its label started at (labels kept by the same nodes are
  one community), or with `consecutiveIds: true` 0, 1, 2, … in that order; a node's ids
  are ascending. Takes `nodeLabels` and `relationshipTypes`. CPU only: on the GPU backend
  it runs on the CPU. In Rust: `sllpa::sllpa` with `SllpaSettings`, a
  `LabelMemory`, `Kernels::sllpa_listen` (one iteration), and `SplitMix64::stream` for
  derived streams. See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- `algo.hdbscan` (`node, label`), with `.stats` (`nodeCount, numberOfClusters,
  numberOfNoisePoints, clusterDistribution`) and `.write` (the label): density-based
  clusters of the vectors in `nodeProperty`, as Neo4j GDS's `gds.hdbscan`. Core
  distances are to the `samples`-th (10) nearest other node, from the k-NN of
  `algo.knn`; then a minimum spanning tree of the mutual-reachability distances, the
  single-linkage hierarchy condensed to clusters of at least `minClusterSize` (5) nodes,
  and the clusters of most stability (excess of mass). `label` is the smallest node id in
  the cluster, or with `consecutiveIds: true` 0, 1, 2, … in that order; -1 for noise.
  `similarity` is `'EUCLIDEAN'` (the default) or `'COSINE'` (distance `1 - cos`).
  Vectors are read and checked as for `algo.kmeans`, from a vector index where one keeps
  them. The spanning tree is an exact O(n²) Prim on every core, for up to tens of
  thousands of nodes. The same result on any number of threads, and on the GPU backend,
  where only the k-NN scores run on the GPU. In Rust: `graphbuff_ann::hdbscan::clusters`;
  `gpubench` has a row for it. See [Graph algorithms](docs/Kernels.md#graph-algorithms).
- In Rust: `Series`, a time series of points in time order with named float columns, built
  with `SeriesBuilder` (points in any order; `Duplicates` settles those at the same time).
  Clones and slices share its chunks of up to 1,024 points.

### Changed

- `algo.hdbscan` and `algo.knn` are several times faster on the CPU for vectors of many
  dimensions, with the same results bit for bit. HDBSCAN of 384-dimensional vectors on 4
  cores: 10,000 in 3.8 s instead of 15.2 s, 20,000 in 16 s instead of 67 s. The k-NN
  scores every pair in 32-bit floats first (`Kernels::vector_scores_of_rows` on the CPU,
  blocks of vectors over tiles of rows) and scores exactly only those that could be among
  a vector's neighbours, with the error bound now applied to the scores rather than to the
  similarities, which for Euclidean vectors far apart let every row through (on the GPU
  too). The spanning tree computes a distance exactly only where a lower bound from 8-bit
  copies of the vectors could improve an edge. With the GPU backend, inputs too small for
  the GPU score their pairs on the CPU this way.
- The export the graph algorithms and GPU kernels run on (`Csr::build`) reads an on-disk
  store's relationship records in one pass, in id order, instead of walking every node's
  relationship lists once per type: 100,000 nodes and 1.3 million relationships in 0.23 s
  instead of 7.6 s, as fast as in memory. The first `algo.*` call after a commit is that
  much quicker. Stores offer such a pass through `GraphStore::relationship_records`
  (default `None`: walk the lists, as before).
- A commit that writes only property values keeps the export: the next `algo.*` call or
  kernel query reuses it with its label sets, labelled subgraphs and unweighted views, and
  reads property columns and relationship weights again. Before, every commit rebuilt it,
  so an `algo.*.write` followed by `algo.modularity` paid for a second export. Creating or
  deleting a node or relationship, or changing a label, still replaces it. `Changes` (from
  `GraphStore::take_changes`) has a new field, `structure`, set by such writes; stores that
  cannot tell report `unknown`, which implies it.
- `algo.louvain` and `algo.leiden` move nodes by colour class (above) instead of one at a
  time in node-id order, so the picks of a colour run in parallel: on the kernel threads,
  and with the GPU backend on the GPU. Communities differ from earlier builds on most
  graphs. On LFR graphs (`communitybench`, 1,000 to 100,000 nodes, `mu` 0.1 to 0.8) the
  mean modularity and NMI are about the same (Louvain modularity 0.4851 before, 0.4852
  after; NMI 0.8134, 0.8142); the standard setting's rows change from `mu` 0.5 (see
  [Community detection quality](docs/Kernels.md#community-detection-quality)). On the
  `gpubench` graph the modularity is 0.1264 against 0.1289. The multi-level example of
  GDS's documentation now gives two Louvain communities (modularity 0.3768) instead of
  GDS's three (0.3816), and a seeded start that puts two triangles and their neighbours
  in one community no longer splits. On the CPU, `gpubench`'s `algo.louvain` takes
  about 70% of the time it did (four threads).
- Louvain's local moving on the GPU backend: each colour's picks are made on the GPU when
  the weights give exact sums (as for label propagation) and twice the total weight is
  below 2^32 units. Gains are compared in `f32` within a bound that covers the CPU's
  `f64` rounding; close ones, and rows of more than 1,024 entries, are decided on the CPU,
  which applies every move, so results are the CPU's exactly. `Kernels::louvain_local_moving`
  takes the colour classes, and `louvain::local_moving_with` lets a backend make a
  colour's picks (`louvain::Proposal`, `louvain::propose`). See
  [GPU kernels](docs/Kernels.md#gpu-kernels).
- Graph algorithm settings are checked by type, and a value of the wrong type names the
  type the setting takes (`` `maxIterations` must be an integer, not FLOAT ``). A
  `relationshipTypes` or `orientation` of the wrong type was reported as an unknown
  setting.

## 0.7.1 — 2026-12-09

### Added

- Storage conversion: `ALTER DATABASE name [IF EXISTS] SET OPTION storage 'persistent'`
  (or `'hybrid'`) converts an existing database, memory ones included. Its last committed
  state, indexes and constraints are copied into a new store that replaces the old one
  like a restore; the database is read-only meanwhile, and node and relationship ids are
  given out anew. `SET OPTION` also changes the other storage options (`sync`,
  `checkpointAfterBytes`, `cacheBytes`, `maxTransactionBytes`) of an existing database.
  From Rust: `DatabaseManager::set_database_storage`. See
  [Databases](docs/Databases.md#changing-the-storage).

### Changed

- `graphbuff-server` creates persistent databases by default: `storage.mode` defaults to
  `persistent` (was `hybrid`). Existing databases keep their storage.
- Bolt is on by default: `server.bolt` defaults to `127.0.0.1:7687`; `bolt = ""` turns it
  off.
- Replacing a database (restore, import, conversion) waits up to 10 seconds for queries
  still running on it instead of failing at once.

### Breaking

- The config file is now `settings.toml` (was `graphbuff.toml`): `config/settings.toml`
  in the release archives, `/etc/graphbuff/settings.toml` in the Docker image, and
  `settings.toml` in the per-user folders. A `graphbuff.toml` where no `settings.toml` is
  is still read, with a warning; one beside a `settings.toml` is not read, also with a
  warning. Docker users who mount their own file mount it over
  `/etc/graphbuff/settings.toml` now.

## 0.7.0 — 2026-12-07

### Added

- Session monitoring: `SHOW CONNECTIONS` lists the client connections (HTTP, Bolt, MCP)
  with who uses them, their user agent, idle time and transactions;
  `TERMINATE CONNECTIONS` closes them and rolls back their transactions (administrators
  any, users their own); `SHOW CONNECTION HISTORY` lists the closed ones, kept in the
  system database (the newest `server.connection_history`, 10000 by default). A Bolt
  `connection_id` is now the id these commands use. See
  [Connections](docs/Features.md#connections-and-their-history).
- `SHOW LOCKS` (administrators): the transaction holding each database's write lock, the
  nodes and relationships it has created, deleted or changed so far, and the writers
  waiting for it. The engine reports the same with `Database::lock_status`, and stores
  their uncommitted changes with `GraphStore::pending_changes`. See
  [Locks](docs/Features.md#locks).
- Reduced precision for embedding models: `precision = "f16"` or `"int8"` in a model's
  `model.toml` (or `embedding.precision` in `graphbuff.toml` for models that set none)
  keeps its weights smaller in memory and, where the hardware allows, runs it faster.
  On the CPU, int8 quantizes the projections per output channel as the model loads and
  multiplies them as integers (AVX-512 VNNI or AVX2), and f16 keeps them as f16 (AVX2,
  FMA and F16C); on a GPU with f16 shaders, f16 runs the products in f16. Elsewhere a
  model runs in f32, with a warning. `f32` stays the default, and its vectors are
  unchanged. `fetch-model.py` takes `--precision`. See
  [Precision](docs/Embeddings.md#precision).
- Shorter vectors from Matryoshka embedding models: `vector.embed(text, model,
  {dimensions: 256})` (also `embedBatch` and `embedChunks`) gives the first 256
  dimensions, cut as the model card says and normalized again. It is optional: without
  `dimensions` vectors stay full length, and only a model whose `model.toml` sets
  `matryoshka = "truncate"` or `"layer-norm"` makes fewer. `fetch-model.py` sets it for
  `nomic-embed-text` (v1.5, `layer-norm`). A vector index's `vector.embedding_model` may
  name such a model with fewer dimensions; the MCP `search` tool embeds with the index's.
  `vector.models()` yields `matryoshka`. See
  [Shorter vectors](docs/Embeddings.md#shorter-vectors-matryoshka).
- Rotary scaling for nomic-bert models: with `rotary_scaling = 2` in `model.toml` (or
  `rotary_scaling_factor` in `config.json`), nomic-embed-text takes inputs up to 8192
  tokens instead of the 2048 it was trained on (Nomic's dynamic NTK scaling). Off by
  default; texts up to the trained length embed as before. The base comes from each
  text's own length, so a vector does not depend on its batch. `fetch-model.py` takes
  `--rotary-scaling`. Number values (`1.5`) are now allowed in `model.toml`. See
  [Longer inputs](docs/Embeddings.md#longer-inputs-rotary-scaling).
- bge-m3's lexical weights and ColBERT vectors: `vector.embedSparse(text, model?,
  options?)` gives a map of token to weight, `vector.embedMulti(…)` a vector per token,
  and `vector.sparseScore(a, b)` and `vector.maxSim(query, document)` score them as
  FlagEmbedding does, also from their stored forms (two lists; one flat list).
  `vector.embedBatch` takes `{output: 'sparse' | 'multi'}`. A model has them with `sparse = true` and `multi_vector = true` in
  `model.toml`; `vector.models()` yields `sparse` and `multiVector`. `fetch-model.py
  bge-m3` converts bge-m3's PyTorch weights and heads to one `model.safetensors` (needs
  torch and safetensors). See
  [Lexical weights and ColBERT](docs/Embeddings.md#lexical-weights-and-colbert-bge-m3).
- Sparse and multi-vector indexes for them: ``CREATE VECTOR INDEX … ON (d.lexTokens,
  d.lexWeights) OPTIONS {indexConfig: {`vector.type`: 'sparse'}}`` (an inverted index) and
  ``… ON d.colbert OPTIONS {indexConfig: {`vector.type`: 'multi', `vector.dimensions`:
  1024}}``, searched with `db.index.vector.queryNodes` / `queryRelationships` and `SEARCH`
  (with filter properties) by the output of `vector.embedSparse` / `vector.embedMulti`.
  Both are exact, the same results as `ORDER BY vector.sparseScore(…)` /
  `vector.maxSim(…)`; a multi-vector index with `vector.hnsw.*` takes candidates from a
  graph of all token vectors. 0.6 and older cannot open a store with either. See
  [Sparse and multi-vector indexes](docs/Vectors.md#sparse-and-multi-vector-indexes).
- Compressed multi-vector indexes: with `` `vector.compression.enabled`: true `` (and
  optionally `vector.compression.bits`, 1, 2, 4 or 8, and `vector.compression.centroids`) a
  multi-vector index keeps each token vector as PLAID does, a k-means centroid and a few
  bits per dimension of its residual: 274 bytes per bge-m3 token at the default 2 bits,
  against 4 KiB. Candidates come from the centroids nearest to each query vector; the best
  are scored exactly from the stored property, so the scores returned are exact while an
  entity can be missed (99 % or more of the best 10 found at 2 bits on clustered test
  vectors). Commits assign new vectors to the centroids; the index is trained again once
  its vectors double. Off by default: other indexes and their results are unchanged. Builds
  from before cannot open a store with a compressed index. See
  [Compressed multi-vector indexes](docs/Vectors.md#compressed-multi-vector-indexes-plaid).
- The centroids of a compressed multi-vector index are saved to a file in the database's
  directory (`plaid-<hash>.cells`), with each token vector's centroid, so the first query
  after a restart encodes the vectors from the store again instead of training the
  centroids and assigning every vector. A vector changed since keeps no stale centroid; a
  file that is missing, damaged or too far out of date is ignored and the index built.
  See [Compressed multi-vector indexes](docs/Vectors.md#compressed-multi-vector-indexes-plaid).

### Changed

- Statements are kept parsed and planned for reuse: a statement run again by its text
  skips parsing, and planning while its plan still fits. Plans are kept per database and
  made again when the indexes or procedures change, or when the counts the planner read
  have more than doubled or halved. HTTP, Bolt and MCP use it, and Rust programs can
  prepare a statement once with `DatabaseManager::prepare` (`PreparedStatement`).
- The planner rewrites more queries into cheaper forms with the same results:
  relationship tests and counts of a bound node (`WHERE (m)-[:T]->()`,
  `COUNT { (m)-->() }`, `size([(m)-->() | 1])`) read the node's degree instead of running
  a subquery per row; `MATCH (n:L) RETURN count(n)` and `MATCH ()-[r:T]->() RETURN count(r)` read the
  store's counts; `ORDER BY n.p LIMIT k` over a label reads an index on `p` in order and
  stops after `k` rows; and a variable-length expansion whose paths are not used and
  whose ends only matter as distinct values finds each end node once. `EXPLAIN` shows
  them.
- `MERGE` and pattern predicates (`WHERE (a)-->(b)`) are planned like `MATCH`, so they
  use index seeks and the same join order.
- Automatic checkpoints of hybrid databases write the snapshot on a thread of their own
  while later commits go on, instead of inside the commit that started them. Commits no
  longer stall while a large graph is written out.
- Persistent databases: concurrent reads share the page cache (a page that is not cached
  is read under the shared lock too), B+tree pages are searched in place, one property is
  read without decoding the others, and log records are checksummed 8 bytes at a time.
- Values are cheaper to copy: strings, lists and maps are shared instead of copied as
  rows pass through projections, `collect`, `UNWIND` and results.
- Bolt reads each connection through a buffer and encodes records straight into the
  outgoing message; the JSON API escapes strings by copying the runs between escapes.
- Loading an embedding model reads its safetensors file one tensor at a time instead of
  all at once, which lowers the peak memory of a load (multilingual-e5-small: from
  1185 to 874 MiB in f32).
- `normalize()` and `IS NORMALIZED` use the `unicode-normalization` crate instead of
  tables generated by the project's own script, and so move from Unicode 17.0 to 18.0.
  Results are the same for every character assigned before; the 68 characters new in
  Unicode 18.0 that have compatibility decompositions (subscript `w`, `y`, `z`, …) now
  change under NFKC and NFKD.
- Time zones come from the `jiff-tzdb` crate (the IANA database, 2026f as before,
  compiled in and the same on every platform) and are read with `jiff`, instead of tables
  generated by the project's own script. Every zone name is accepted as before. Offsets
  are now right in a few places where the old tables were wrong: `Antarctica/Troll`
  switches to `+02:00` each summer (it stayed at `+00:00`), and in 43 zone names (links
  included) the last change before the yearly rule takes over is no longer missed (for
  example `Europe/London` in 1995, `Europe/Vilnius` 1999–2002, `Pacific/Norfolk`
  2015–2019).
- Gzip files for `LOAD CSV` and bulk import are decompressed with the `flate2` crate
  (pure Rust, also in the browser build) instead of the engine's own decoder. Files read
  as before, several members and trailing zero bytes included; a file whose header sets
  reserved flags is now refused, as RFC 1952 says.
- CSV for `LOAD CSV` and bulk import is decoded with the `csv-core` crate. Records,
  null and empty fields, line numbers and errors are as before; a UTF-8 BOM is now also
  skipped when the first read from a file or URL returns fewer than 3 bytes.
- The server logs the GPU adapter it uses at startup: `queries: graph kernels on the GPU
  (wgpu, AMD Radeon RX 5700 XT (Vulkan))` with `gpu = true`, and `device: gpu (…)` in the
  embedding line with `device = "gpu"`. The embedding models' GPU is now set up at startup,
  so a machine without one stops the server with an error instead of failing the first
  `vector.embed`.
- JSON is read with the `serde_json` crate, `=~` matches with the `regex` crate (the
  engine still parses Java's syntax and gives the same errors), and the server parses
  request heads with `httparse`. Most input reads as before. The differences: JSON nested
  more than 127 levels, or with numbers beyond the range of a float (`1e400`), is
  refused, and `-0` is a float; JSON error messages are worded differently. Without `m`,
  `$` and `\Z` match only at the very end of the string, and `(?i)` folds case as Unicode's
  simple case folding does (the Kelvin sign matches `k`). Malformed request heads that
  were accepted before are refused with `400`: a space before the colon or in a header
  name, control characters in header values, header lines that continue the one before.
- The web client (`LOAD CSV` from URLs, the MCP bridge, OAuth client metadata) parses
  response status lines, headers and chunk sizes with `httparse`. Responses from real
  servers read as before, and a status line without a reason phrase (`HTTP/1.1 200`) is
  now accepted. Malformed responses that were accepted before are refused: a version
  other than `HTTP/1.0` or `HTTP/1.1`, a status code that is not three digits, control
  characters in the reason phrase or a header value, header lines with no colon, a space
  before the colon or in the name, header lines that continue the one before, a
  whitespace-only line ending the head, more than 100 headers, and chunk sizes with
  leading spaces, a `+` or more than 16 digits.
- The graph of an approximate multi-vector index (`vector.type: 'multi'` with
  `vector.hnsw.*`) is saved to a file in the database's directory, as dense HNSW graphs
  are, so the first query after a restart loads it instead of building it again. A file
  that is missing, damaged or out of date is ignored and the graph built. See
  [Sparse and multi-vector indexes](docs/Vectors.md#sparse-and-multi-vector-indexes).
- SHA-256, HMAC and base64 in the server and the CLI now use the `sha2`, `hmac` and
  `base64` crates instead of their own code, and constant-time comparison of secrets the
  `subtle` crate. Hashes, tokens and encodings are unchanged. Salts for password hashes,
  secrets, tokens and transaction ids come from the operating system through the
  `getrandom` crate; salts and transaction ids were a hash of the process's random hash
  keys, a counter and the clock before.

### Fixed

- Over Bolt, a user command slower than `logs.slow_query_ms` went to `query.log` as it
  was written, password included. Administrative statements are now logged by what they
  do (`CREATE USER bob`), as in `security.log`, over every protocol.
- A role on a database now holds through an alias for it when opening a transaction
  (`POST /db/{alias}/tx`, Bolt `BEGIN` with `db`) and in its statements, as it already
  did for queries run on their own; it also holds for the databases chosen on the MCP
  OAuth consent page and for the MCP memory database.
- HTTP, Bolt and MCP now treat a statement alike around running it: it is listed for
  `SHOW TRANSACTIONS` only once it is authorized (Bolt listed it first), and user,
  transaction and settings commands are counted in the query metrics and logged if
  slow over HTTP too, as they were over Bolt.
- Restoring or importing over an existing database (`overwrite`) deleted the old one
  before the new one was in place: if moving it in, opening it or writing the catalog
  then failed, both were gone, and the catalog could list a database with no files.
  The old one is now set aside until the catalog names the new one, comes back as it
  was (read-only too) if anything fails, and is moved back on the next start after a
  crash in between. Dropping a read-only database whose catalog could not be written
  brought it back writable; it stays read-only.
- The catalog's directory is synced after the catalog is replaced, so that a crash
  cannot bring back the one before. Saved vector index files are flushed before they
  replace the old ones, so that a crash does not leave one that has to be built again.
- The error for `CALL { … } IN TRANSACTIONS` in an explicit transaction had a run of
  spaces in the middle of a sentence.
- A query nested very deeply (thousands of `[`, `(`, `NOT`, …) overflowed the stack and
  ended the process; nesting past 128 levels is now a syntax error.
- A long chain of operators (`1 + 1 + …`, `a AND b AND …`, `m.a.b…`, `x[0][0]…`: tens
  of thousands of terms, well within the request size limit) overflowed the stack when
  the query was planned, run or dropped, and ended the process. An expression more than
  1000 levels deep, counting brackets and chained operators together, is now a syntax
  error; items of a list, arguments and columns side by side do not add up.
- A Bolt `Time` or `DateTime` parameter whose offset is the smallest 64-bit integer
  panicked the connection's thread instead of being refused.
- The request for an OAuth client's metadata document (`mcp.oauth_client_hosts`) is sent
  with `\r\n` line endings and no indented header line; a strict server could refuse it.

### Breaking

- `Value::String`, `Value::List` and `Value::Map` hold `Arc<str>`, `Arc<[Value]>` and
  `Arc<BTreeMap<String, Value>>` instead of `String`, `Vec<Value>` and `BTreeMap`, so that
  copying a value shares them. Build them with `Value::from` or `.into()`; read them with
  `as_str`, `as_list` and `as_map`.

## 0.6.0 — 2026-11-27

### Added

- GPU in the release builds: the servers in the macOS (Metal) and Windows (Direct3D 12 or
  Vulkan) archives are built with the `gpu` feature, and two new Linux archives,
  `graphbuff-linux-x86_64-gpu.tar.gz` and `graphbuff-linux-aarch64-gpu.tar.gz` (glibc
  2.35 or newer, Vulkan), have it too. `gpu = true` in `[queries]` runs graph kernels on
  the GPU, `device = "gpu"` in `[embedding]` the embedding models; both stay off by
  default. The static Linux archives and the Docker image have no GPU. See
  [Prebuilt binaries](docs/Install.md#prebuilt-binaries).
- Filtered vector search: `MATCH (d:Doc) SEARCH d IN (VECTOR INDEX name FOR $vector WHERE
  d.tenant = 5 LIMIT 10) SCORE AS score` finds the nearest entities that match a filter, on
  exact and HNSW indexes, for nodes and relationships. The properties to filter on are
  declared with the index: `CREATE VECTOR INDEX … ON d.embedding WITH [d.tenant, d.year]`.
  The syntax is Neo4j's (Cypher 25). See [Filtered search](docs/Vectors.md#filtered-search).
  Existing stores open as they are; 0.5 and older cannot open a store with such an index.
- The graphs of HNSW vector indexes are saved in the directories of hybrid and persistent
  databases, so that the first query after a restart does not build them again. See
  [Approximate indexes](docs/Vectors.md#approximate-indexes-hnsw).

- API tokens, for programs: `CREATE TOKEN laptop [FOR USER u] [ACCESS READ | WRITE]
  [ON DATABASE db, …] [EXPIRES IN n DAYS | HOURS | EXPIRES NEVER]`, `SHOW TOKENS`,
  `DROP TOKEN`, and offline `graphbuff-server tokens`. A token logs in as
  `Authorization: Bearer gbt_…` or with Bolt's `bearer` scheme, and may do what its user
  may, up to its own cap and never administration. It reads only and expires after 90 days
  unless made otherwise. See [Users and TLS](docs/Users.md).
- An MCP (Model Context Protocol) endpoint for AI agents such as Claude and Cursor: set
  `bind` in the new `[mcp]` section of the config file, and agents connect to
  `http://ADDRESS/mcp` with an API token. It speaks MCP 2026-07-28 and the
  `initialize`-based 2025-06-18 and 2025-11-25, without sessions. Tools: `list_databases`,
  `read_cypher` (refuses queries that write) and `write_cypher` (only for tokens that may
  write, with `dry_run`). Results are compact and capped (`max_rows`, `max_result_kb`), and
  a query is cancelled when its client leaves. Over MCP nobody is more than an editor:
  administration and `LOAD CSV` are refused. Tool calls are limited per token and user,
  and counted in `/metrics`. See [MCP](docs/MCP.md).

- Schema procedures, with Neo4j's names: `db.schema.nodeTypeProperties()`,
  `db.schema.relTypeProperties()` (properties and their types per label and relationship
  type) and `db.schema.visualization()` (which relationship types connect which labels).
  They sample 1000 nodes per label and relationships per type (`{sampleSize: n}`). The MCP
  endpoint has a `get_schema` tool built on them. See [Cypher](docs/Cypher.md).
- `graphbuff-server mcp`: MCP over standard input and output, for agents that start their
  MCP servers as programs (Claude Desktop). It passes messages to a running server's MCP
  endpoint (`--url`), with the API token in env `GRAPHBUFF_MCP_TOKEN`. See
  [MCP](docs/MCP.md#connecting-an-agent).
- MCP tools to explore a graph without writing Cypher: `get_node` (by id, or by label and
  property), `neighbors` (relationships per type, then neighbours spread over the types, or
  up to 3 hops) and `find_path` (shortest paths, up to 10 hops). See [MCP](docs/MCP.md).
- `vector.embedding_model` in a vector index's `indexConfig` records the embedding model of
  its vectors (checked against the installed models), shown by `SHOW INDEXES`. 0.5 and older
  cannot open a store with such an index. See [Vectors](docs/Vectors.md#vector-indexes).
- MCP `search` tool: nodes by meaning (vector index, the text embedded with the index's
  model), by words (full-text index) or both (reciprocal rank fusion), with filters on the
  index's filter properties. See [MCP](docs/MCP.md).
- OAuth 2.1 for hosted MCP clients (claude.ai, ChatGPT): with `mcp.public_url` set,
  `graphbuff-server` is its own authorization server. Users log in on its page and choose
  read or write and the databases; the client gets hour-long access tokens that work only
  at the MCP endpoint, and rotating refresh tokens. Clients are identified by client
  metadata documents or listed in `mcp.oauth_clients`; PKCE (S256) is required.
  `mcp.trusted_proxies` lets the login throttle see clients behind a proxy. See
  [MCP](docs/MCP.md#hosted-clients-oauth).
- A memory that MCP agents share: with `mcp.memory_database` set, the tools `remember`,
  `recall` and `forget` keep entities, facts about them and relations in that database,
  with who wrote each. Everyone who may read it may add to it, also with a read-only
  token. `recall` searches by meaning and by words (by words only without embedding
  models). See [MCP](docs/MCP.md#shared-memory).
- Two more embedding model architectures: `xlm-roberta` (multilingual-e5-base and
  -large, bge-m3) and `nomic-bert` (nomic-embed-text v1 and v1.5), set with
  `architecture` in `model.toml`. `fetch-model.py` reads the architecture from the
  model's `config.json` and knows `multilingual-e5-small`, `multilingual-e5-base` and
  `nomic-embed-text`. A model whose `config.json` names another `model_type` than its
  `architecture` is skipped, with the right architecture in the warning. See
  [Models](docs/Embeddings.md#models).
- Chunks of long texts: `CALL vector.chunk(text, model?, {size, overlap, task})` splits a
  text by the model's tokenizer into pieces that fit it, cut at blank lines, sentences or
  words, with their character offsets; `CALL vector.embedChunks(…)` also embeds them,
  all in one batch. See [Long texts](docs/Embeddings.md#long-texts-chunks).
- Embedding models with F16 or BF16 weights (`model.safetensors`) load: half the download
  and the disk of F32. They are widened to F32 as they load, so they take as much memory
  and run as fast as F32; vectors differ from the F32 model's by about 1e-3 (F16) or 1e-2
  (BF16).

### Fixed

- A search of an HNSW vector index stops at the query's timeout or when it is cancelled;
  before, only once it was done.
- Bolt: the operators of `EXPLAIN` and `PROFILE` plans carry their arguments under `args`,
  the key Neo4j drivers read, so that drivers show each operator's details, estimated
  rows, and profiled rows and time. Before, they were sent as `arguments` and dropped.

## 0.5.0 — 2026-11-23

### Added

- Text embeddings with local models: `vector.embed(text, model?, options?)`,
  `CALL vector.embedBatch(texts, …)` and `CALL vector.models()`. They use BERT-family
  sentence encoders (MiniLM, BGE, E5, GTE) from Hugging Face files, run on the CPU or the
  GPU. Models go in the model folder (`[embedding]` in `graphbuff.toml`; `config/model/`
  in the release archives, `/models` in the Docker image), and `fetch-model.py` downloads
  a known one. Server feature `embed`, on in the release builds; `graphbuff_embed_*`
  metrics. See [Text embeddings](docs/Embeddings.md).
- Text indexes: `CREATE TEXT INDEX … FOR (n:L) ON (n.p)` (also on relationships). `MATCH`
  uses them to seek `n.p STARTS WITH $s`, `ENDS WITH $s` and `CONTAINS $s`.
- Lookup indexes: `CREATE LOOKUP INDEX … FOR (n) ON EACH labels(n)` and
  `FOR ()-[r]-() ON EACH type(r)`, listed by `SHOW INDEXES` (label and type scans need
  none).
- Write procedures: `db.create.setNodeVectorProperty` and
  `db.create.setRelationshipVectorProperty`, and procedures registered with
  `ProcedureSignature::writes()`, which set properties and labels through their context.
  `SHOW PROCEDURES` and `dbms.procedures()` gain a `mode` column. A query may end with a
  call to a `VOID` procedure.
- Point indexes: `CREATE POINT INDEX … FOR (n:L) ON (n.p)` (also on relationships).
  `MATCH` uses them to seek `point.distance(n.p, $c) < $r` and
  `point.withinBBox(n.p, $lo, $hi)` instead of filtering every candidate.
- `ALTER DATABASE … SET ACCESS READ ONLY | READ WRITE`, database aliases
  (`CREATE` / `ALTER` / `DROP ALIAS`, `SHOW ALIASES`) and `DROP DATABASE … DUMP DATA`
  (a backup in `dumps/` first). `SHOW DATABASES` gains `access` and `aliases` columns.
- Relationship constraints (`FOR ()-[r:T]-() REQUIRE … IS UNIQUE | IS NOT NULL |
  IS RELATIONSHIP KEY`) and property type constraints (`REQUIRE n.p IS :: INTEGER | FLOAT`)
  on nodes and relationships. `SHOW CONSTRAINTS` gains `entityType` and `propertyType`.
- A release archive for ARM64 Linux, `graphbuff-linux-aarch64.tar.gz` (static, musl).
- `graphbuff-cli`, a command-line client for `graphbuff-server` (line editor, Cypher
  highlighting, colors), shipped in the release archives and the Docker image.
- `CALL { … } IN TRANSACTIONS` for batched updates (`OF n ROWS`, `ON ERROR`,
  `REPORT STATUS`).
- Full-text indexes: `CREATE FULLTEXT INDEX`, `db.index.fulltext.queryNodes` and
  `queryRelationships`.
- `SHOW TRANSACTIONS` and `TERMINATE TRANSACTIONS`.
- `GET /metrics`: Prometheus metrics, for administrators and the token.
- Roles on one database: `GRANT ROLE r ON DATABASE db TO user`.
- Bolt 5.6–5.8 and the manifest handshake.
- Per-query memory limit, `queries.max_memory_mb` (default: a quarter of the machine's
  memory); a query over it fails with `MemoryLimit` and is rolled back.
- Failed logins lock a client out for a while (`security.max_failed_logins`,
  `security.login_lockout_seconds`).
- Approximate vector indexes (HNSW): `vector.hnsw.enabled`, `vector.hnsw.m` and
  `vector.hnsw.ef_construction` in `indexConfig`. Candidates are rescored exactly; indexes
  without these settings stay exact.
- `server.cors_origins`: browser apps on the listed origins may call the HTTP API (CORS
  headers and preflights).
- `security.log`: an audit trail of user, role and database changes, terminated
  transactions, backups and restores (who, from where, outcome), and failed logins.
- `SHOW FUNCTIONS` and `dbms.functions()`; `SHOW SETTINGS` on the server (administrators);
  `OPTIONAL CALL` for procedures and subqueries.
- `LOAD CSV` reads gzip files, and `http://` / `https://` URLs under the prefixes in
  `storage.load_csv_urls` (redirects only within them); `Database::set_csv_urls` for
  embedders. Bulk import reads `.csv.gz` too.
- `Database::execute_streaming` and `Session::execute_streaming` with a `RowSink`, for
  rows handed over as a read-only query produces them.

### Changed

- Release binaries and the Docker image are built with TLS support.
- Minimum Rust version 1.100.
- Results stream: an auto-commit read-only query sends its rows to Bolt `PULL`s as they
  are produced, and over HTTP a result past 64 KiB goes out as a chunked `200`; a
  failure after that ends the JSON with `"error"` instead of `"stats"`.
- Aggregation keeps only its groups, not its input rows, so it needs far less memory.
- `SHOW INDEXES` lists `vector.hnsw.enabled` for every vector index.
- The documentation removed from the README is back as `docs/` pages; vector search is
  documented.

### Breaking

- Storage formats: persistent 12, hybrid snapshot and log 9, memory snapshot 9 (point,
  text and lookup index definitions). Stores written in older formats, including those of
  0.4, are no longer read: opening one fails with an error saying its format is no longer
  supported.
- `ProcedureSignature` has a new public field, `mode`: build signatures with
  `ProcedureSignature::new` (and `.writes()`) rather than a struct literal.

## 0.4.0 — 2026-11-19

### Breaking

- `graphbuff-server` takes its settings from one TOML file, `graphbuff.toml`, with
  sections `[server]`, `[storage]`, `[security]`, `[queries]` and `[logs]`. The
  command-line options are gone except `--config FILE` and `--help`; an old option is
  refused with the setting that replaces it. `graphbuff.conf`, `GRAPHBUFF_DATA`,
  `GRAPHBUFF_LOG_DIR` and `GRAPHBUFF_LOG_LEVEL` are no longer read.
- User accounts live in the system database of the data directory and are always on:
  every request except `/health` needs a login. `--users`, `GRAPHBUFF_USERS` and
  `users.txt` are gone; a 0.3 `users.txt` is not read, so create the accounts again.
- The server needs an administrator to start: from `GRAPHBUFF_ADMIN_USER` /
  `GRAPHBUFF_ADMIN_PASSWORD[_FILE]`, a prompt on a terminal, or the offline
  `graphbuff-server admin init`. Passwords need at least 8 characters.

### Server

- Argon2id password hashes; older hashes are replaced at the next login.
- Offline `admin init` and `admin reset-password` on a data directory no server is using.
- Release archives ship `config/graphbuff.toml`; the Docker image reads
  `/etc/graphbuff/graphbuff.toml`.

### Cypher

- Vector indexes: `CREATE VECTOR INDEX`, `db.index.vector.queryNodes` and
  `queryRelationships` (exact top-k), `vector.similarity.cosine` and `.euclidean`;
  scoring on the GPU with the `gpu` feature.
- openCypher TCK: all 3,896 scenarios pass.

### Storage

Persistent format 9, hybrid snapshot and log 6; 0.3 databases open as they are.

## 0.3.0 — 2026-11-17

### Breaking

- The CLI (shell, import, backup, restore, check) is gone; `graphbuff-server` is the only
  program. Backup, restore and consistency checks run on a live server over HTTP; bulk
  CSV import is `DatabaseManager::import_database` in Rust.
- The Docker image keeps user accounts, so clients log in. Set
  `GRAPHBUFF_ADMIN_PASSWORD` (or `GRAPHBUFF_ADMIN_PASSWORD_FILE`) on the first start to
  create the administrator.

### Server

- The first administrator from `GRAPHBUFF_ADMIN_USER` and
  `GRAPHBUFF_ADMIN_PASSWORD[_FILE]` when there are no users; the users file is written
  mode 600 on Unix.
- A config file, a default data directory with logs, and a clean shutdown on SIGTERM
  and Ctrl-C.

### Cypher

- openCypher TCK: 3,894 of 3,896 scenarios.
- Map projections, pattern comprehensions, label expressions, named time zones, temporal
  truncation, and stricter compile-time checks.

## 0.2.0 — 2026-11-15

- Relicensed under `AGPL-3.0-only`.
- A WebAssembly build of the engine for browsers (`crates/wasm`).
- Cypher: `normalize()` and `IS NORMALIZED`.
- Bolt: connections close gracefully, so clients get the final reply.

## 0.1.0 — 2026-11-14

First release.
