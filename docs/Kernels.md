# CSR adjacency export

`Database::csr()` returns the last committed state's relationships in compressed sparse row
form (`graphbuff::Csr`), the layout GPU kernels and graph algorithms work on:
nodes get dense `u32` indexes in id order, and each relationship type has an outgoing and
an incoming `CsrAdjacency` (`offsets`, `targets`, `rels`), rows sorted by target.

```rust
let csr = db.csr()?;
let follows = csr.type_id("FOLLOWS").unwrap();
let out = csr.adjacency(follows, graphbuff::Direction::Outgoing);
let i = csr.node_index(alice).unwrap();
for &j in out.neighbors(i) {
    println!("{}", csr.node_id(j).0);
}
```

The export is built on the first call after a commit, on a snapshot (writers keep
committing), and shared until a commit creates or deletes a node or relationship or changes
a label. A commit that writes only property values (`SET n.x = …`, an `algo.*.write`)
keeps it; property columns and weighted views are read again. 100,000 nodes and 1.3 million
relationships: 0.23 s in memory and on disk, 32 MiB (`cargo run --release -p graphbuff
--example csrbench`). `Csr::build` exports any `GraphStore`; an on-disk store is read in one
pass over its relationship records (`GraphStore::relationship_records`), others by walking
each node's outgoing relationships.

## Kernels

`graphbuff::Kernels` is the interface an execution backend implements over the export;
`CpuKernels` is the CPU implementation (threads for independent work) and the fallback
when there is no GPU. They work on dense node indexes and flat arrays:

* `expand`: a batch of source rows to their relationships (`ExpandBatch`: input row,
  target, relationship), in `Csr::expand` order.
* `propagate`: one hop of walk counts per node (a whole-graph multi-hop `count(*)`; walks
  may reuse a relationship, Cypher paths may not). `bfs`: hop distances up to a depth.
* `filter`: a numeric property `Column` (`Column::build(store, &csr, "age")`) compared with
  a constant, three-valued like Cypher (`Mask`, with `and`/`or`/`not`; `label_mask` for
  labels); `select` keeps the rows that pass.
* `aggregate`: `count(*)`, `count`, `sum`, `avg`, `min`, `max` over rows, equal to the
  engine's results; `aggregate_counts` over walk counts. `top_n`: `ORDER BY … LIMIT n`.

```rust
let k = graphbuff::CpuKernels::new();
let age = db.read(|s| graphbuff::Column::build(s, &csr, "age"))?;
let all: Vec<u32> = (0..csr.node_count() as u32).collect();
let adults = k.select(&all, &k.filter(&age, graphbuff::CmpOp::Ge, &18.into()));
let stats = k.aggregate(&age, &adults); // stats.avg, stats.max, ...
```

On the `csrbench` graph (CPU, 100,000 nodes): a two-hop `sum` 6 ms (Cypher 15.6 s), a
filtered aggregate 1.5 ms (69 ms), `ORDER BY … LIMIT 10` 3 ms (68 ms).

## Graph algorithms

Procedures run graph algorithms as kernels over the export (cached per committed state; in
a transaction, built from what it sees). Each takes an optional configuration map:

* `nodeLabels`: a label or a list (`'*'` or an empty list: all, the default). The
  algorithm runs on the subgraph induced by the nodes with at least one of the labels:
  only those nodes are yielded, and only relationships with both ends among them count.
  The subgraph is an export of its own (`Csr::induced`), kept with the full export for the
  last few label sets.
* `relationshipTypes`: a type or a list (`'*'` or an empty list: all, the default).
* `orientation`, where it applies: `'NATURAL'`, `'REVERSE'` or `'UNDIRECTED'`.
* The procedure's own settings, below.

Each setting has a type and a default. A value of another type, or an unknown key, fails
the call; a null value counts as left out.

| Procedure | Yields | Settings |
|---|---|---|
| `algo.pageRank(config)` | `node, score` | `maxIterations` (20), `dampingFactor` (0.85), `tolerance` (1e-7); Neo4j GDS formula |
| `algo.wcc(config)` | `node, componentId` | weakly connected components; the id of the smallest node in each, or with `consecutiveIds` (false) 0, 1, 2, … in that order; `seedProperty` (none), below |
| `algo.scc(config)` | `node, componentId` | strongly connected components; ids as `algo.wcc`, `consecutiveIds` (false); `orientation`, below |
| `algo.triangleCount(config)` | `node, triangleCount` | as an undirected simple graph |
| `algo.localClusteringCoefficient(config)` | `node, localClusteringCoefficient` | `2T / (d(d-1))` as an undirected simple graph; 0 where `d < 2`, below |
| `algo.k1coloring(config)` | `node, color` | distance-1 colouring as an undirected simple graph: colours 0, 1, 2, … that no two neighbours share; `randomSeed` (0), below |
| `algo.kcore(config)` | `node, coreValue` | core value as an undirected simple graph: the largest `k` with the node in the k-core, below |
| `algo.labelPropagation(config)` | `node, communityId` | label propagation communities as an undirected weighted graph; `relationshipWeightProperty` (none: weight 1), `seedProperty` (none), `maxIterations` (10), `randomSeed` (0), `consecutiveIds` (false), below |
| `algo.sllpa(config)` | `node, communityIds` | overlapping communities by speaker–listener label propagation as an undirected weighted graph; `relationshipWeightProperty` (none: weight 1), `maxIterations` (20), `minAssociationStrength` (0.2), `randomSeed` (0), `consecutiveIds` (false), below |
| `algo.louvain(config)` | `node, communityId, intermediateCommunityIds` | Louvain communities as an undirected weighted graph; `relationshipWeightProperty` (none: weight 1), `seedProperty` (none), `maxLevels` (10), `maxIterations` (10), `tolerance` (0.0001), `gamma` (1.0), `includeIntermediateCommunities` (false), `consecutiveIds` (false), below |
| `algo.leiden(config)` | `node, communityId, intermediateCommunityIds` | Leiden communities, each connected, as an undirected weighted graph; the settings of `algo.louvain` with `theta` (0.01) and `randomSeed` (0), below |
| `algo.kmeans(config)` | `node, communityId, distanceFromCentroid, silhouette` | k-means clusters of a vector property; `nodeProperty` (required), `k` (10), `maxIterations` (10), `deltaThreshold` (0.05), `numberOfRestarts` (1), `initialSampler` (`'uniform'`), `seedCentroids` (none), `similarity` (`'EUCLIDEAN'`), `computeSilhouette` (false), `randomSeed` (0), `consecutiveIds` (false); no relationships, below |
| `algo.hdbscan(config)` | `node, label` | density-based clusters of a vector property, -1 for noise; `nodeProperty` (required), `minClusterSize` (5), `samples` (10), `similarity` (`'EUCLIDEAN'`), `consecutiveIds` (false); no relationships, below |
| `algo.knn(config)` | `node1, node2, similarity` | the exact k-nearest-neighbour graph of a vector property; `nodeProperty` (required), `topK` (10), `similarityCutoff` (0), `similarity` (`'COSINE'`); no relationships, below |
| `algo.correlate(label, key, config)` | `node1, node2, correlation, points` | the pairs of nodes whose time series in property `key` move together; `column`, `period`, `window`, `timezone` (none), `values` (`'pctChange'`), `minPoints` (10), `minCorrelation` (0), `topK` (10); no relationships, below |
| `algo.modularity(config)` | `communityId, modularity` | each community's share of the modularity of the communities in `communityProperty` (required); `relationshipWeightProperty` (none: weight 1), below |
| `algo.conductance(config)` | `community, conductance` | each community's conductance; `communityProperty` (required), `relationshipWeightProperty` (none: weight 1), below |
| `algo.bfs(sourceNode, config)` | `node, depth` | from a node or a list (those outside `nodeLabels` left out); `maxDepth` (-1 = none); nearest first |

Every algorithm but `algo.bfs`, `algo.modularity` and `algo.conductance` also has a
`.stats` and a `.write` form ([Stats and write forms](#stats-and-write-forms)).
`algo.knn.write` and `algo.correlate.write` create relationships; the others set a node
property.

Every `algo.*` procedure returns the same result on any number of CPU threads, and the
same on the GPU backend as on the CPU (PageRank scores bit for bit). A component is
identified by its smallest node id, or with `consecutiveIds` by 0, 1, 2, … in the order of
those ids.

`algo.k1coloring` colours nodes greedily in priority order: each takes the smallest
colour that none of its neighbours before it has, so it uses at most one colour more than
the highest degree. Nodes with more neighbours (a self-loop does not count) come first,
then those with a higher draw from a generator seeded with `randomSeed` (any integer; one
draw per node in id order), then those with a smaller id. The same graph and seed give the
same colouring; another seed can give another one. A node without neighbours has colour 0.
It runs on the GPU with the GPU backend ([GPU kernels](#gpu-kernels)).

`algo.wcc` with `seedProperty` keeps component ids from an earlier run, as Neo4j GDS's
`gds.wcc` does:

* Seeds: the property's value at each node. An integer from 0 up is a seed; a negative
  integer, `null` or no value is none. Any other value fails the call, naming the node and
  the property.
* Seeded components: nodes with the same seed are in one component, even when no
  relationship joins them. A component holding seeds has the smallest of them as its id.
  So when a relationship joins two seeded components, both take the smaller seed.
* Components without a seed: id `s + 1 + v`, where `s` is the largest seed among the nodes
  the call covers and `v` the component's smallest node id. Ids stay above every seed and
  do not depend on other unseeded components. An id beyond the integer range fails the
  call.
* No seed at all (the property is missing everywhere): the ids are those without
  `seedProperty`.
* `consecutiveIds: true` cannot be combined with `seedProperty`; the call fails.
* The components come from the same kernel as without seeds, on the GPU too; the seeds are
  applied on the CPU afterwards, in node-id order, so the ids are the same on every
  backend and any number of threads.

Writing the ids back and seeding the next run with them keeps them stable: after adding
nodes or relationships, each old component keeps its id, a component that joined others
takes the smallest of their ids, and a new one gets an id above all of them. A component
that a delete split keeps its id on both sides; a run without `seedProperty` separates
them.

```cypher
CALL algo.wcc.write({writeProperty: 'component'});
// … later, after changes:
CALL algo.wcc.write({seedProperty: 'component', writeProperty: 'component'});
```

`algo.scc` yields each node's strongly connected component:

* Two nodes are in the same component when each reaches the other over relationships of
  the chosen types, followed in their direction. Every node is in exactly one component;
  a node on no cycle (a self-loop does not count) is a component of its own.
* `componentId` is the smallest node id in the component, as for `algo.wcc`, or with
  `consecutiveIds: true` 0, 1, 2, … in the order of those smallest ids.
* `orientation`: `'NATURAL'` (the default) and `'REVERSE'` give the same components;
  `'UNDIRECTED'` gives the weakly connected components, the same as `algo.wcc`.
* Tarjan's algorithm with an explicit stack, linear in nodes and relationships; a path of
  millions of nodes does not overflow the thread's stack. The partition is unique and the
  ids follow from it, so the result does not depend on the number of threads. The GPU
  backend finds the components by forward–backward colouring
  ([GPU kernels](#gpu-kernels)), with the same result.
* Names and columns follow Neo4j GDS's `gds.scc.stream`, with `node` for `nodeId`; GDS
  numbers its components another way.

`algo.kcore` yields each node's core value, an integer:

* The k-core is the largest subgraph in which every node has at least `k` neighbours. A
  node's core value is the largest `k` such that it is in the k-core. The largest core
  value is the graph's degeneracy.
* Neighbours are counted in the simple undirected graph of the chosen nodes and types:
  direction is ignored (`orientation` is accepted and ignored), parallel relationships and
  the two directions between a pair count once, and self-loops do not count.
* A node without neighbours has 0, a node of a tree 1, a node of a cycle 2, and a node of
  a complete graph on `n` nodes `n - 1`.
* Nodes are peeled in order of degree (Batagelj–Zaversnik, linear in nodes and
  relationships). The core values are unique, so the result does not depend on the order
  or on the number of threads. The GPU backend finds them by h-index iteration
  ([GPU kernels](#gpu-kernels)), with the same result.
* Names and columns follow Neo4j GDS's `gds.kcore.stream`, with `node` for `nodeId`;
  GDS yields `coreValue` as a float, this procedure as an integer.

`algo.labelPropagation` finds communities by label propagation, deterministically:

* The graph is undirected: `orientation` is accepted and ignored, and parallel
  relationships and the two directions between a pair add up. Each relationship weighs 1,
  or with `relationshipWeightProperty` the value of that property (1 where it is missing
  or `null`; a negative, infinite, NaN or non-numeric value fails the call). Self-loops
  and pairs of weight 0 do not vote.
* Start: every node has a label of its own. With `seedProperty`, nodes with the same
  integer from 0 up start with one label. A node with a negative value, `null` or no value
  starts alone; any other value fails the call, naming the node.
* Update order: the graph is coloured once as `algo.k1coloring` does with `randomSeed` 0.
  An iteration updates colour 0, then 1, 2, …; the nodes of one colour update together
  from their neighbours' current labels. They are never neighbours, so the result does not
  depend on the order within a colour or on the number of threads.
* Update rule: a node takes the label with the largest summed weight among its
  neighbours. On a tie it keeps its own label if that is among the tied ones, else takes
  the tied label it ranks highest. A node without votes keeps its label. Weights are added
  in a fixed order, so the sums are the same on every run.
* Tie ranks: each node ranks the labels in an order of its own, drawn from `randomSeed`
  (default 0; any integer, a negative one standing for its two's-complement bits).
  * Node `v` ranks label `l` by `mix32(l ^ mix32(v ^ key))`, where `mix32` is the
    32-bit integer hash `lowbias32` and `key = mix32(lo ^ mix32(hi))` for the seed's low
    and high 32 bits.
  * `v` and `l` are positions in node-id order among the nodes the call covers. A label is
    the position of the node it started at, or of the smallest node with its seed.
  * Distinct labels always rank differently at a node, so no further tie-break is needed.
* It stops after an iteration that changes no label, or after `maxIterations` (a positive
  integer).
* `communityId` is the smallest node id in the community, as for `algo.wcc`, or with
  `consecutiveIds: true` 0, 1, 2, … in the order of those smallest ids. Seed values only
  group the start; they are not ids.
* In the first iteration most labels are distinct, so most votes tie. Since each node
  ranks the labels its own way, no label wins ties everywhere. (With one order for every
  node, such as the smallest label first, the labels it favours spread across groups in
  the first iteration; see [Community detection quality](#community-detection-quality).)
  A label can still cross a single relationship between two dense groups and merge them:
  in a ring of four 4-cliques with `randomSeed: 7`, two of the cliques end in one
  community. Seeds avoid this where the groups are known.
* One kernel call per iteration, on the GPU with the GPU backend when the weights allow
  exact sums there ([GPU kernels](#gpu-kernels)), else on the CPU; the call can be
  cancelled or time out between iterations.
* Names and columns follow Neo4j GDS's `gds.labelPropagation.stream`, with `node` for
  `nodeId`. Unlike GDS: the update order is fixed rather than set by GDS's threads, so the
  result is the same on every run; a seed value is not kept as the community id; and
  `nodeWeightProperty` and `minCommunitySize` are not taken.

`algo.sllpa` finds overlapping communities by speaker–listener label propagation (SLPA,
Xie, Szymanski and Liu, 2011), deterministically for a given `randomSeed`. A node can be
in several communities:

* The graph is undirected and weighted as for `algo.labelPropagation`: `orientation` is
  accepted and ignored, parallel relationships and the two directions between a pair add
  up, and `relationshipWeightProperty` gives the weights (1 where missing or `null`).
  Self-loops and pairs of weight 0 do not vote.
* Memory: every node starts remembering its own label once. Each iteration adds one label
  to every node's memory, so after `maxIterations` (default 20; 1 to 1,000,000) each
  holds `maxIterations + 1` labels, counted with repeats.
* An iteration:
  * Speaking: every node draws one label from its memory, each with probability count /
    size, and sends it to all its neighbours.
  * Listening: every node takes the label with the largest summed weight among the labels
    its neighbours sent, and adds it to its memory. A tie is drawn among the tied labels.
    A node without votes adds the label it spoke.
  * Every node reads the memories as they were before the iteration.
* Randomness comes only from SplitMix64. In iteration `t` (from 0), node `v` draws from
  `SplitMix64::new(seed).stream(t).stream(v)`, where `stream(k)` is a generator seeded
  with the number the parent would give after `k` others. Its first number picks the
  label it speaks (the label at which the counts, added by label, pass the number modulo
  the memory's size); its second breaks a tie (modulo the number of tied labels, counted
  by label). `v` is the position in node-id order among the nodes the call covers, and
  `seed` is `randomSeed` (any integer; a negative one stands for its two's-complement
  bits). Every node has its own stream, so the result does not depend on the order of
  nodes or the number of threads.
* After the last iteration a node keeps each label whose share of its memory (count /
  size) is at least `minAssociationStrength` (default 0.2, from 0 to 1). A node with no
  such label keeps its most frequent one, the smallest on a tie, so every node is in at
  least one community. At strength `s` a node is in at most `1 / s` communities; at 1, in
  exactly one.
* Communities: the nodes keeping a label form a community; labels kept by exactly the same
  nodes are one community. A community's id is the id of the node its label started at
  (for merged labels, the smallest of those). That node need not be a member. The rule
  of `algo.wcc` does not carry over: overlapping communities can share their smallest
  node, but never their starting node. With `consecutiveIds: true` the ids are 0, 1,
  2, … in the order of those node ids.
* `communityIds` lists a node's community ids, ascending.
* One kernel call per iteration (`Kernels::sllpa_listen`), on the CPU with the GPU backend
  too; the call can be cancelled or time out between iterations.
* How a node splits its memory between two groups depends on how uniform each group's
  memories became, so a node shared by two dense groups can end up on one side for some
  seeds. In two 8-cliques sharing a node, with `maxIterations: 100` and
  `minAssociationStrength: 0.1`, the shared node keeps both cliques' labels for 34 of the
  seeds 0 to 39. More iterations make memories more uniform; a lower strength keeps weaker
  memberships, and some noise from the first iterations.
* Names and columns follow Neo4j GDS's `gds.sllpa.stream`, with `node` for `nodeId` and
  `communityIds` as a column of its own rather than in a `values` map. Unlike GDS:
  `maxIterations` has a default; the draws come from per-node streams of `randomSeed`, so
  the result is the same on every run and on any number of threads; and relationship
  weights are taken.

`algo.louvain` finds communities by the Louvain method, deterministically:

* The graph is undirected and weighted as for `algo.labelPropagation`: `orientation` is
  accepted and ignored, parallel relationships and the two directions between a pair add
  up, and `relationshipWeightProperty` gives the weights (1 where missing or `null`).
* Modularity is that of `algo.modularity`: the sum over communities of
  `L/m - gamma (d/2m)^2`, with `L` the weight inside the community, `d` its nodes'
  weighted degrees (a self-loop counts twice) and `m` the total weight. `algo.modularity`
  on the result gives Louvain's modularity at `gamma` 1.
* Start: every node in a community of its own. With `seedProperty`, nodes with the same
  integer from 0 up start in one community; a node with a negative value, `null` or no
  value starts alone, and any other value fails the call, naming the node.
* Local moving: a node may join a community it has relationship weight to (its self-loop
  and relationships of weight 0 aside). The gain of joining community C is
  `k_C - d_C * gamma * k / 2m`, with `k_C` the node's weight to C, `d_C` the weighted
  degree of C without the node, `k` the node's weighted degree. A node picks the community
  of largest gain, on a tie the smallest community, if that gain is above the gain of
  staying.
* Move order: each level colours its graph as `algo.k1coloring` does (seed 0), so that no
  two nodes of a colour are neighbours. A pass visits the colours in order:
  * every node of the colour picks from the communities as they were before the colour;
  * then the picks apply in node order, each only if its gain over staying is still above
    0 with the community degrees the colour's earlier moves left.

  A node's weights to communities do not change within its colour, because none of its
  neighbours moves then. The picks of a colour are independent, so they run in parallel
  (on the kernel threads, or on the GPU) and the result does not depend on how.
* Passes stop after one that moves nothing, one gaining less modularity than `tolerance`,
  or `maxIterations` passes.
* Aggregation: each community becomes one node of the next level's graph. Weights between
  communities add up, and the weight inside a community becomes its self-loop, so
  modularity carries over. Local moving then runs on that graph, every node starting
  alone.
* Levels stop after one that merges nothing (it is not kept, unless it is the first) or
  after `maxLevels`.
* Sums run in a fixed order, so the result is the same on every run and on any number of
  threads.
* `communityId` is the smallest node id in the community, as for `algo.wcc`, or with
  `consecutiveIds: true` 0, 1, 2, … in the order of those smallest ids. Seed values only
  group the start; they are not ids.
* `intermediateCommunityIds`, with `includeIntermediateCommunities: true`, lists the
  community after each level, by the same smallest-node-id rule; its last entry is
  `communityId`. Otherwise it is `null`. It cannot be combined with `consecutiveIds`.
* `gamma` above 1 gives more and smaller communities, below 1 fewer and larger ones. In a
  ring of cliques joined by single relationships, at `gamma` 1 Louvain joins neighbouring
  cliques once the ring has more cliques than a clique's weighted degree.
* One kernel call per level for the colouring, one for local moving and one for
  aggregation; with the GPU backend, the colouring and local moving can run on the GPU
  ([GPU kernels](#gpu-kernels)). The call can be cancelled or time out between them and
  between passes.
* Names and columns follow Neo4j GDS's `gds.louvain.stream`, with `node` for `nodeId`.
  Unlike GDS: nodes move by colour in a fixed order rather than as GDS's threads go, so
  the result is the same on every run (communities can differ from GDS's, as on the
  multi-level example of its documentation); ids are the smallest node ids, and a seed
  value is not kept as the community id; `gamma` is taken; and `minCommunitySize` is not.

`algo.leiden` finds communities by the Leiden method (Traag, Waltman and van Eck, 2019),
deterministically for a given `randomSeed`. It is Louvain with a refinement phase, so
every community is connected:

* Graph, weights, modularity, `gamma` and the start (`seedProperty`) are those of
  `algo.louvain`. `algo.modularity` on the result gives Leiden's modularity at `gamma` 1.
* Each level has three phases:
  * Local moving: as in `algo.louvain`, with the same gain, tie rule, move order by
    colour, `tolerance` and `maxIterations`.
  * Refinement: inside each community from local moving, every node starts as a refined
    community of its own. Nodes are visited in node-id order. A node is considered only
    while it is still alone and well connected to its community S: its weight to the rest
    of S is at least `gamma * k * (d_S - k) / 2m` (`k` its weighted degree, `d_S` that of
    S). It may join a refined community R of S that it has relationship weight to, that is
    well connected to S by the same test (R's weight to the rest of S, R's weighted
    degree), and whose gain `k_R - d_R * gamma * k / 2m` (as in local moving) is at least
    0. Staying alone gains 0.
  * Aggregation: each refined community becomes one node of the next level's graph, as in
    `algo.louvain`. The next level starts with the refined communities of one local moving
    community together.
* Randomness: the node draws among staying and its candidates, with probability
  proportional to `exp(gain / theta)`, the gain in weight units as above. Smaller `theta`
  (a positive number) is closer to always taking the largest gain; larger is closer to a
  uniform draw among gains of at least 0. When every gain is 0, staying alone is as likely
  as any candidate. Level `l` draws from SplitMix64 seeded with `randomSeed + l` (one
  number per draw, nodes in order), and the probabilities are added in a fixed order:
  staying, then the candidates by refined community.
* A level's communities are its refined communities. Levels stop after one whose
  refinement leaves every node of its graph alone (it is not kept, unless it is the first)
  or after `maxLevels`.
* Connectivity: a node joins only a refined community it has relationship weight to, and
  the next level joins only refined communities with weight between them, so every
  community, at every level, is connected (over relationships of weight above 0). On a
  graph where Louvain moves a bridge out of a community and leaves the rest in two
  unconnected parts, Leiden keeps the parts apart. Nodes without relationships stay alone,
  even when seeded together.
* `communityId`, `consecutiveIds` and `intermediateCommunityIds` are those of
  `algo.louvain`; the intermediate entries are each level's refined communities.
* `randomSeed`, an integer from 0 up, defaults to 0, so repeated calls give the same
  result. Sums run in a fixed order, so the result is the same on any number of threads.
* One kernel call per level for the colouring, one for local moving, one for refinement
  and one for aggregation. With the GPU backend the colouring and local moving can run on
  the GPU; the refinement stays on the CPU, as its draws depend on the nodes before.
  The call can be cancelled or time out between them and between passes.
* Names and columns follow Neo4j GDS's `gds.leiden.stream`, with `node` for `nodeId`.
  Unlike GDS: `randomSeed` defaults to 0 rather than a random seed; local moving moves the
  nodes by colour in a fixed order; ids are the smallest node ids, and a seed value is not kept as
  the community id; and `minCommunitySize` is not taken. Only modularity is optimized (no
  CPM).

`algo.kmeans` clusters the nodes by the vector in property `nodeProperty`, with Lloyd's
method. It reads no relationships: `relationshipTypes` and `orientation` are unknown
settings.

* Vectors: every node of `nodeLabels` needs a non-empty list of numbers in `nodeProperty`,
  all of one dimension. A missing value, an empty list, an item that is not a finite
  number, a number outside the range of 32-bit floats or another dimension fails the call,
  naming the node and the problem; `nodeLabels` can leave out nodes without one.
  Vectors are rounded to 32-bit floats; with `'COSINE'` they are first scaled to unit
  length in 64-bit floats, and an all-zero vector fails the call.
* Vector indexes: where a vector index on a label among `nodeLabels` (any, if
  `nodeLabels` is all) and on `nodeProperty`, with the same similarity, keeps the vectors,
  they are read from it; it holds the same 32-bit rows, so the result is the same as
  from the property. Inside a transaction the property is read.
* `similarity`: `'EUCLIDEAN'` (squared distance) or `'COSINE'` (spherical k-means:
  unit vectors, nearest by the largest dot product, centroids scaled back to unit length
  after each update). Either in any case.
* Start: `initialSampler` `'uniform'` takes `k` distinct nodes, each equally likely;
  `'kmeans++'` takes the first uniformly and each next one with odds its squared distance
  to the nearest centroid so far, stopping early when every vector is on a centroid. Draws
  come from SplitMix64 seeded with `randomSeed` (an integer from 0 up), one generator for
  all restarts. `seedCentroids`, a list of `k` lists of numbers of the vectors'
  dimension, gives the start instead; it cannot be combined with `initialSampler` or with
  `numberOfRestarts` above 1.
* Iterations: each assigns every node to its nearest centroid (the lowest-numbered on a
  tie) in one kernel call, then moves each centroid to the mean of its nodes, summed in
  64-bit floats in node-id order. It stops after `maxIterations`, or after an iteration
  in which the share of nodes that changed cluster (all of them in the first) is at most
  `deltaThreshold`, from 0 to 1. The call can be cancelled or time out between kernel
  calls.
* Empty clusters: a centroid that an assignment leaves without nodes moves to the node
  farthest from its own centroid (the smallest node id on a tie), each node taken by one
  empty centroid at most, in centroid order. If every node left is on its centroid, it
  stays where it is. With `'COSINE'`, a centroid whose nodes sum to zero stays where
  it is.
* Fewer than `k` clusters: with `k` above the number of nodes there are as many clusters
  as nodes; k-means++ stops at the number of distinct vectors; and a cluster can end
  empty, as above. Empty clusters have no id and no centroid.
* `numberOfRestarts` runs from that many starts. The run with the smallest sum of
  `distanceFromCentroid` wins, the first on a tie.
* `distanceFromCentroid` is the distance to the final centroid of the node's cluster:
  Euclidean, or `1 - cos` with `'COSINE'`.
* `silhouette` is null unless `computeSilhouette` is true. Then it is the exact silhouette
  `(b - a) / max(a, b)` with the same distance: `a` the node's mean distance to the rest
  of its cluster, `b` its smallest mean distance to another cluster; 0 for a node alone in
  its cluster, with only one cluster, or where `a` and `b` are both 0. It takes `n²`
  distances of `d` dimensions (10 billion for 100,000 nodes), on every core; the call can
  be cancelled or time out between batches.
* `communityId` is the smallest node id in the cluster, or with `consecutiveIds` 0, 1,
  2, … in that order.
* The result is the same on any number of threads, and the same on the GPU backend,
  which finds the nearest centroids on the GPU and checks near ties on the CPU
  ([GPU kernels](#gpu-kernels)).
* Names and columns follow Neo4j GDS's `gds.kmeans.stream`, with `node` for `nodeId`.
  Unlike GDS: `similarity` is taken; `randomSeed` defaults to 0 rather than a random
  seed and is at least 0; ids are the smallest node ids, not the cluster numbers 0 to
  `k - 1`; and vectors are read from a vector index where one keeps them.

```cypher
CALL algo.kmeans({nodeLabels: 'Doc', nodeProperty: 'embedding', k: 20, similarity: 'COSINE'})
YIELD node, communityId SET node.topic = communityId
```

`algo.knn` yields the exact k-nearest-neighbour graph of the vectors in property
`nodeProperty`: for each node, the `topK` other nodes most similar to it. It reads no
relationships: `relationshipTypes` and `orientation` are unknown settings.

* Vectors: as for `algo.kmeans`, from the property or a vector index that keeps them,
  with the same checks and errors. Vectors are rounded to 32-bit floats; with
  `'COSINE'` they are first scaled to unit length.
* `similarity`: `'COSINE'` (the default) or `'EUCLIDEAN'`, in any case. The similarity is
  that of the vector indexes and `vector.similarity.*`, from 0 to 1, higher meaning
  nearer: `(1 + cos) / 2` for cosine, `1 / (1 + d²)` for Euclidean. The dot product or the
  squared distance of the two 32-bit vectors is summed in 64-bit floats in dimension
  order, so a pair has the same similarity both ways, bit for bit.
* `topK`, at least 1, is the number of neighbours per node. A node never has itself as a
  neighbour; with `topK` at or above the number of other nodes, every other node is one.
* `similarityCutoff`, from 0 to 1, leaves out neighbours of lower similarity; equal is
  kept. A node can have fewer than `topK` neighbours, or none.
* The result is exact: every pair of nodes is scored, `n²` scores of `d` dimensions on
  every core; the call can be cancelled or time out between batches of nodes. The pairs
  are scored first in 32-bit floats, blocks of nodes against tiles of rows that stay in
  cache, and the pairs that could be among a node's neighbours within those scores' error
  bound are scored again in 64-bit floats, so the result is that of the 64-bit scores, bit
  for bit.
* Rows come by `node1` in node-id order, then by similarity, highest first, the smaller
  `node2` id first on a tie. Equal similarities are equal bit for bit, so the result is
  the same on any number of threads.
* With the GPU backend, the GPU scores the pairs and the CPU scores again those that
  could be among a node's neighbours within the GPU scores' error bound, so the result is
  the CPU's, bit for bit ([GPU kernels](#gpu-kernels)).
* `algo.knn.write` creates one relationship of type `writeRelationshipType` per row, from
  `node1` to `node2`, with the similarity in property `writeProperty`
  ([Stats and write forms](#stats-and-write-forms)). Two nodes that are each other's
  neighbours get a relationship each way.
* Names and columns follow Neo4j GDS's `gds.knn.stream`, with `node1` and `node2`. Unlike
  GDS: the result is exact rather than from NN-descent, so `sampleRate`,
  `deltaThreshold`, `maxIterations`, `randomJoins`, `initialSampler` and `randomSeed` are
  not taken; one vector property is compared (`nodeProperty`, not `nodeProperties`);
  `similarity` is taken in place of a per-property metric, and the similarities are
  those of the vector indexes.

In Rust, `graphbuff_ann::knn::top_k` computes the neighbours of `VectorRows` with any
kernels.

```cypher
CALL algo.knn({nodeLabels: 'Doc', nodeProperty: 'embedding', topK: 5, similarityCutoff: 0.8})
YIELD node1, node2, similarity
RETURN node1.title, node2.title, similarity
```

`algo.correlate` yields the pairs of nodes with label `label` whose time series in property
`key` move together, by Pearson's correlation. It reads no relationships, and takes one label
as an argument: `nodeLabels`, `relationshipTypes` and `orientation` are unknown settings.

* `values`: what is compared. By default the changes, `'pctChange'`: the difference as a
  fraction of the value before. `'logReturn'` is the natural logarithm of the ratio, and
  `'diff'` the difference, for values that can be 0 or negative, such as temperatures.
  `'level'` compares the values themselves: two prices that both rose over the years then
  correlate, even if they never move on the same days.
* Times: a pair is compared at the times that both series have a value. A change goes from one
  such time to the next, so that both changes cover the same time, whatever points are missing
  in one of them. A change that does not exist, such as a fraction of 0, is left out.
* `period`, such as `'1d'` or `'1h'`: takes the last value of each such
  [period](Cypher.md#periods) first, as `ts.resample` does. Needed for series whose points are
  not at the same instants.
* `window`, such as `'90d'` or `'1y'`: only the points later than that long before the last
  point of all the series, as in `ts.rolling`.
* `timezone`: whose calendar `period` and `window` follow. Without it, that is the time zone of
  the series. If they have different ones, it must be given.
* `column`: the column to compare. Without it, that is the only one, or the one called close in
  any case. A series without the column fails the call.
* `minPoints`, at least 2: the fewest changes (values for `'level'`) that a pair must have in
  common. Pairs with fewer have no correlation, as two or three points nearly always seem to
  move together. `points` tells how many there were.
* `minCorrelation`, from -1 to 1, leaves out pairs of lower correlation; equal is kept. The
  default leaves out those that move against each other, and suits `algo.louvain`, which takes
  no negative weights.
* `topK`, at least 1: a pair is kept if it is among so many of the highest correlations of
  either node, the smaller node id first on a tie. So a node can have more than `topK` pairs.
* A constant series, or one that always changes by the same, has no correlation with any other,
  and is in no pair. Nodes without the property are left out. A value that is not a time series
  fails the call.
* Each pair is computed and yielded once, with the smaller node id in `node1`. Rows come by
  `node1` in node-id order, then by correlation, highest first, then by `node2`. The result is
  the same on any number of threads.
* Cost: the series are read one after the other, in persistent storage only the pages in the
  window. What stays in memory is one column, 8 bytes per point (per period with `period`), and
  8 more for the times unless other series have the same ones. Every pair is then compared on
  every core, fastest where series have the same times and no gaps. Time limits, cancelling and
  the memory limit stop both parts.
* `algo.correlate.write` leaves one relationship of type `writeRelationshipType` per pair, from
  `node1` to `node2`, with the correlation in property `writeProperty`. It can run again:
  * a relationship of the type between the two nodes, in either direction, that has a number in
    the property is updated, and further ones are deleted;
  * those between nodes with the label whose pair is no longer found are deleted. So use a type
    for these relationships alone;
  * relationships without a number in the property, and those to other nodes, stay as they are.

```cypher
CALL algo.correlate.write('Stock', 'prices', {period: '1d', window: '1y', minCorrelation: 0.6,
  writeRelationshipType: 'MOVES_WITH', writeProperty: 'correlation'}) YIELD relationshipsWritten;
CALL algo.louvain.write({nodeLabels: 'Stock', relationshipTypes: 'MOVES_WITH',
  relationshipWeightProperty: 'correlation', writeProperty: 'group'}) YIELD communityCount;
```

`algo.hdbscan` clusters the nodes by the density of the vectors in property
`nodeProperty`, with HDBSCAN; nodes in no dense region are noise. It reads no
relationships: `relationshipTypes` and `orientation` are unknown settings.

* Vectors: as for `algo.kmeans`, from the property or a vector index that keeps them,
  with the same checks and errors.
* `similarity`: `'EUCLIDEAN'` (the default) or `'COSINE'`, in any case. The distance is
  Euclidean, or `1 - cos` (from 0 to 2) between the unit vectors. The squared distance or
  the dot product of the two 32-bit vectors is summed in 64-bit floats in dimension
  order, so a pair has the same distance both ways, bit for bit.
* Steps:
  1. Core distance: the distance to the `samples`-th nearest other node (the node itself
     not counted), or to the farthest with fewer other nodes. The neighbours are those of
     `algo.knn` (`graphbuff_ann::knn::top_k`; equal similarities by node id), and the
     distance to each is computed again from the vectors rather than from the similarity.
  2. Mutual-reachability distance of two nodes: the largest of their core distances and
     their distance. A minimum spanning tree of it, by Prim from the first node: each step
     adds the nearest node outside the tree, the smallest node id on a tie. A pair's
     distance is computed only where a lower bound on it could improve the pair's edge:
     the bound comes from 8-bit copies of the vectors (a quarter of the memory, so that
     they stay in cache), less how far each vector is from its copy.
  3. The single-linkage hierarchy of the tree's edges, the edges of one distance merged at
     once. It depends only on which nodes are connected below each distance, so not on
     which spanning tree a tie chose.
  4. The condensed tree, from the top, with `λ = 1 / distance` (infinite at 0, for equal
     vectors): where a cluster splits into two or more parts of at least `minClusterSize`
     nodes, each becomes a new cluster; smaller parts fall out of the cluster as noise of
     it. A cluster's stability is `Σ (λ_p - λ_birth)` over its nodes, `λ_p` where node
     `p` leaves it.
  5. Excess of mass, from the leaves up: a cluster is chosen unless its children's chosen
     clusters have a larger total stability (on a tie, the cluster). The root, every node,
     can be chosen if there are at least `minClusterSize` nodes; then there is no noise.
  6. A node's label is its chosen cluster: the one it fell out of, or an ancestor of it.
     A node under no chosen cluster is noise.
* `minClusterSize` is at least 2, `samples` at least 1. With fewer nodes than
  `minClusterSize`, every node is noise. A larger `samples` smooths the density: small
  groups merge with their neighbours, or become noise.
* `label` is the smallest node id in the cluster, or with `consecutiveIds` 0, 1, 2, … in
  that order; -1 for noise.
* Cost: the k-NN and the spanning tree each bound `n²` distances of `d` dimensions on
  every core; memory is O(n·d). On 4 cores: 3.9 seconds for 20,000 16-dimensional
  vectors, 3.8 seconds for 10,000 and 16 seconds for 20,000 384-dimensional ones, growing
  with `n²`: up to tens of thousands of nodes (`cargo run --release -p graphbuff-ann
  --example hdbscanbench -- N DIMS`). The call can be
  cancelled or time out between phases and every 256 steps of the tree.
* The result is the same on any number of threads. On the GPU backend the k-NN scores run
  on the GPU as for `algo.knn`, with the CPU's result bit for bit; the rest runs on the CPU
  ([GPU kernels](#gpu-kernels)).
* Names and columns follow Neo4j GDS's `gds.hdbscan.stream`, with `node` for `nodeId`.
  Unlike GDS: the spanning tree is an exact Prim over all pairs rather than Borůvka over a
  k-d tree, so `leafSize` is not taken; `similarity` is taken (GDS is Euclidean only);
  labels are the smallest node ids, or with `consecutiveIds` consecutive, rather than
  numbers of the condensed tree; the root is chosen only with at least `minClusterSize`
  nodes; and vectors are read from a vector index where one keeps them.

In Rust, `graphbuff_ann::hdbscan::clusters` clusters `VectorRows` with any kernels.

```cypher
CALL algo.hdbscan({nodeLabels: 'Doc', nodeProperty: 'embedding', minClusterSize: 10, similarity: 'COSINE'})
YIELD node, label WHERE label <> -1
RETURN label, count(*) AS size ORDER BY size DESC
```

`algo.triangleCount` and `algo.localClusteringCoefficient` count on the simple undirected
graph of the chosen nodes and types: direction is ignored (`orientation` is accepted and
ignored), parallel relationships and the two directions between a pair count once, and
self-loops do not count.

* `triangleCount` (`T`) is the number of triangles through the node.
* `localClusteringCoefficient` is `2T / (d(d-1))`, where `d` is the node's number of
  distinct neighbours, itself left out: the share of its pairs of neighbours that are
  neighbours too. It is 0 when `d` is 0 or 1. Names and columns follow Neo4j GDS's
  `gds.localClusteringCoefficient.stream` (`triangleCountProperty` is not taken).
* The triangle counts come from the same kernel on the CPU and the GPU, and `T` and `d`
  are integers, so the coefficient is one correctly rounded division, the same on both.

`algo.modularity` and `algo.conductance` score the communities that a node property
assigns, with the names and columns of Neo4j GDS's `gds.modularity.stream` and
`gds.conductance.stream`. They yield one row per community, by ascending id.

* `communityProperty` names the property. An integer from 0 up is a community id. A node
  with a negative value, `null` or no value is in no community and has no row, but its
  relationships still count below. Any other value fails the call, naming the node.
* The graph is undirected: `orientation` is accepted and ignored, and parallel
  relationships add up. Each relationship weighs 1, or with `relationshipWeightProperty`
  the value of that property (1 where it is missing or `null`; a negative, infinite, NaN
  or non-numeric value fails the call).
* For a community C: `L` is the weight of the relationships with both ends in C (a
  self-loop once), `d` the sum of the weighted degrees of its nodes (a self-loop twice),
  `cut` the weight of those with exactly one end in C, and `m` the weight of all
  relationships, each once.
* `modularity` is C's share `L/m - (d/2m)^2` (resolution 1). The rows add up to the
  modularity of the assignment, `sum(modularity)`. If `m` is 0, every share is 0.
* `conductance` is `cut/d`, from 0 to 1, or `null` if `d` is 0 (C's nodes have no
  relationships, or only ones weighing 0), so `avg(conductance)` leaves C out.
* Sums run in a fixed order, so the rows are the same on any number of threads. With
  integer weights each value is exact up to one rounding while `4m^2` stays below 2^53.

```cypher
CALL algo.wcc() YIELD node, componentId SET node.community = componentId;
CALL algo.modularity({communityProperty: 'community'}) YIELD modularity RETURN sum(modularity);
```

```cypher
CALL algo.pageRank({nodeLabels: 'Person', relationshipTypes: 'FOLLOWS'}) YIELD node, score
RETURN node.name, score ORDER BY score DESC LIMIT 10
```

On the `csrbench` graph (100,000 nodes, 1.3 million relationships, in memory): PageRank
104 ms, components 52 ms, triangles 184 ms.

### Stats and write forms

The graph algorithms (all of the above but `algo.bfs`, `algo.modularity` and
`algo.conductance`) come in three forms, as in Neo4j GDS:

* `algo.<name>(config)`: the stream form above, one row per node (per neighbour for
  `algo.knn`, per pair for `algo.correlate`).
* `algo.<name>.stats(config)`: runs the same computation and changes nothing. It yields
  one row: a summary of the result, then `computeMillis`.
* `algo.<name>.write(config)`: runs it and sets node property `writeProperty` of every
  node it covered. It yields the stats row, then `writeMillis` and
  `nodePropertiesWritten`. `algo.knn.write` creates relationships instead (below) and
  yields `relationshipsWritten` in place of `nodePropertiesWritten`, and so does
  `algo.correlate.write`, with `relationshipsDeleted`.

All three take the same configuration. The write form also takes `writeProperty`, and
`algo.knn.write` and `algo.correlate.write` `writeRelationshipType` too: non-empty strings, which it requires; for
the stream and stats forms they are unknown settings.

| Procedure | `.stats` columns before `computeMillis` | `.write` stores |
|---|---|---|
| `algo.wcc`, `algo.scc` | `componentCount, componentDistribution` | `componentId` |
| `algo.labelPropagation` | `communityCount, ranIterations, didConverge, communityDistribution` | `communityId` |
| `algo.sllpa` | `communityCount, ranIterations, overlappingNodeCount, communityDistribution` | the list `communityIds` |
| `algo.louvain` | `communityCount, ranLevels, modularity, modularities, didConverge, communityDistribution` | `communityId`, or with `includeIntermediateCommunities` the list `intermediateCommunityIds` |
| `algo.leiden` | `communityCount, ranLevels, modularity, modularities, nodeCount, didConverge, communityDistribution` | as `algo.louvain` |
| `algo.kmeans` | `communityDistribution, centroids, averageDistanceToCentroid, averageSilhouette` | `communityId` |
| `algo.hdbscan` | `nodeCount, numberOfClusters, numberOfNoisePoints, clusterDistribution` | `label`, -1 for noise |
| `algo.knn` | `nodesCompared, nodePairsConsidered, similarityPairs, similarityDistribution` | a relationship per row, with its `similarity` |
| `algo.correlate` | `nodesCompared, nodePairsConsidered, correlatedPairs, correlationDistribution` | a relationship per pair, with its `correlation` |
| `algo.k1coloring` | `nodeCount, colorCount, ranIterations, didConverge` | `color` |
| `algo.kcore` | `degeneracy` | `coreValue` |
| `algo.triangleCount` | `globalTriangleCount, nodeCount` | `triangleCount` |
| `algo.localClusteringCoefficient` | `averageClusteringCoefficient, nodeCount` | `localClusteringCoefficient` |
| `algo.pageRank` | `ranIterations, didConverge, centralityDistribution` | `score` |

The columns:

* `nodeCount`: the nodes the computation covered (those of `nodeLabels`).
* `componentCount`, `communityCount`: the distinct ids among them.
* `numberOfClusters`, `numberOfNoisePoints` (HDBSCAN): the clusters, and the nodes labelled
  -1. `clusterDistribution` is the sizes of the clusters, as `communityDistribution`; noise
  is not counted in it.
* `componentDistribution`, `communityDistribution`: the sizes of the components or
  communities. `min`, `max`, `p50`, `p75`, `p90`, `p95`, `p99` and `p999` are integers;
  `mean`, the nodes per component, is a float. For `algo.sllpa` a node counts in each of
  its communities, so `mean` is the memberships per community.
* `overlappingNodeCount` (SLLPA): the nodes in more than one community.
* `centralityDistribution`: the PageRank scores, with the same keys and `stdDev`, all
  floats.
* `ranIterations` and `didConverge`:
  * label propagation: the iterations run, and whether the last one changed no label
    (rather than reaching `maxIterations`);
  * PageRank: the iterations run, and whether the last one moved no score by more than
    `tolerance`;
  * k1coloring: always 1 and `true`, since the greedy colouring has no conflicts to fix;
  * SLLPA: `ranIterations` only, always `maxIterations`, since it runs them all.
* `ranLevels`: the levels kept, the length of `intermediateCommunityIds`.
* `modularities`: the modularity of each level at `gamma`; `modularity` is the last one.
  At `gamma` 1, `algo.modularity` on the written `communityId` gives the same value, up
  to rounding.
* `didConverge` (Louvain, Leiden): whether the run stopped at a level that merged nothing,
  rather than at `maxLevels`.
* `centroids` (k-means): the centroid of each cluster, a list of floats, in the order of
  the clusters' ids.
* `averageDistanceToCentroid`, `averageSilhouette` (k-means): the means of
  `distanceFromCentroid` and `silhouette`; `averageSilhouette` is null unless
  `computeSilhouette` is true.
* `colorCount`: the colours used. `degeneracy`: the largest core value.
* `globalTriangleCount`: the triangles in the graph, the sum of `triangleCount` over 3.
* `averageClusteringCoefficient`: the mean of `localClusteringCoefficient`.
* `nodesCompared` (k-NN): the nodes of `nodeLabels`, `n`. `nodePairsConsidered`: the
  pairs of distinct nodes scored, `n(n - 1)`. `similarityPairs`: the rows of the stream
  form, the relationships the write form creates. `similarityDistribution`: their
  similarities, with the keys of `centralityDistribution`.
* For `algo.correlate`, `nodesCompared` are the nodes that have a series, `n`, and
  `nodePairsConsidered` are `n(n - 1) / 2`. `correlatedPairs` are the rows of the stream form,
  and `correlationDistribution` their correlations.
* `computeMillis`: the time from the start of the call to the end of the computation.
  `writeMillis`: the time to hand the values over for writing.

Percentiles and means:

* A percentile is the nearest rank: over the `n` sorted values, `pX` is the value at rank
  `ceil(X/100 × n)`, counted from 1 (`p999` is the 99.9th percentile, at rank
  `ceil(0.999 × n)`). The rank is worked out in integers, so it is exact.
* Means and `stdDev` (the population standard deviation) add the values in ascending
  order.
* Without nodes (for k-NN and correlation, without pairs), every entry of a distribution map is `null`, as is
  `averageClusteringCoefficient`; `degeneracy` is 0.
* Like the stream results, the stats are the same on every run and on any number of
  threads; only `computeMillis` and `writeMillis` vary.

Writing:

* The write form is a write procedure (mode `WRITE`). A query that calls it is a writing
  query: it needs write access, and a read-only database, transaction or user refuses it
  with the error of any other write.
* It writes only the nodes the computation covered: with `nodeLabels`, those with one of
  the labels. Other nodes keep their values. A value already there is replaced, whatever
  its type. `consecutiveIds` applies to the written ids as to the streamed ones.
* `algo.knn.write` creates one relationship per row of the stream form, from `node1` to
  `node2`, of type `writeRelationshipType`, with property `writeProperty` the similarity.
  It changes no node and no relationship already there: a second call adds another set.
* The values and relationships are written when the call returns, as for every write procedure. The rest of
  the query and later statements of the same transaction see them, and a rollback undoes
  them. A call that fails, times out or is cancelled writes nothing.
* It runs on the graph the writing query sees. While the query's transaction has changed
  nothing (a `CALL algo.<name>.write(…)` on its own, or the first statement of a
  transaction), that is the last committed state, so the call uses its cached export,
  undirected views and columns, and the database's kernels (the GPU's with the GPU
  backend). After a change (a write clause before the call, an earlier statement of the
  transaction, or an earlier call's writes in the same query) it builds an export of the
  transaction's state for the call and runs on the CPU kernels. The results are the same
  either way.

Unlike Neo4j GDS: there are no `mutate` or `estimate` forms and no `writeConcurrency`
setting. The only timing columns are `computeMillis` and
`writeMillis`: there is no `preProcessingMillis`, `postProcessingMillis` or
`configuration`. Percentiles are exact nearest-rank values rather than histogram
estimates. `algo.louvain.stats` also yields `didConverge`.

```cypher
CALL algo.louvain.write({writeProperty: 'community'}) YIELD communityCount, modularity;
CALL algo.modularity({communityProperty: 'community'}) YIELD modularity RETURN sum(modularity);
CALL algo.pageRank.stats({maxIterations: 50}) YIELD ranIterations, didConverge, centralityDistribution
RETURN ranIterations, didConverge, centralityDistribution.p99;
```

### Community detection quality

`communitybench` (an example of the engine crate) scores `algo.louvain`, `algo.leiden` and
`algo.labelPropagation`, with `algo.wcc` as a baseline, against ground-truth communities.
Each runs through Cypher in its write form, with default settings. Per algorithm:

* communities: the distinct ids written;
* modularity: `algo.modularity` on the written ids;
* NMI: the normalised mutual information with the ground truth, normalised by the
  arithmetic mean of the two entropies, `I(X; Y) / ((H(X) + H(Y)) / 2)`, the default of
  scikit-learn's `normalized_mutual_info_score`. It is 1 for the same partition and about
  0 for independent ones;
* time: `computeMillis` and the whole call. These depend on the machine, so none are
  given here.

The output is a table per graph and a summary by `mu`, or one JSON document with
`--json`. Graphs:

* **LFR** (Lancichinetti, Fortunato and Radicchi, 2008): a seeded generator of
  unweighted graphs with planted communities that do not overlap, swept over `mu` at fixed
  `n` and seed. The defaults are the standard setting: `--n 1000 --k 20 --maxk 50 --t1 2
  --t2 1 --minc 20 --maxc 100 --seed 1`, `--mu 0.1,0.2,…,0.8`; `--quick` runs `mu` 0.1,
  0.4 and 0.7. The `ground truth` row scores the planted communities.
  * Degrees follow a power law of exponent `t1` up to `maxk`, with a mean of `k` in
    expectation. Community sizes follow one of exponent `t2` in `[minc, maxc]`.
  * Each node has `(1 - mu)` of its degree inside its community, rounded at random.
  * Edges come from stub matching inside the communities, then between them. A self-loop
    or a parallel edge is rewired by swapping with a placed edge.
* **SNAP**: `--snap EDGES COMMUNITIES`, for example `com-dblp.ungraph.txt` and
  `com-dblp.top5000.cmty.txt` from [SNAP](https://snap.stanford.edu/data/com-DBLP.html).
  * The edge list is loaded with the bulk import ([Import](Import.md)) into a persistent
    store in a scratch directory, removed afterwards (`--dir` chooses it).
  * SNAP's communities overlap. NMI counts only the nodes of the graph that are in exactly
    one community; the output gives how many there are. The communities and the
    modularity count every node.

```bash
cargo run --release -p graphbuff --example communitybench
cargo run --release -p graphbuff --example communitybench -- --snap com-dblp.ungraph.txt com-dblp.top5000.cmty.txt
```

The first command, the standard setting with seed 1, gives the numbers below. The
algorithms are deterministic, so they are the same on every machine. "Mixing" is the
generated graph's share of edges between communities. Q is the modularity. Communities are
listed as planted / Louvain / Leiden / label propagation.

| mu | Mixing | NMI Louvain | NMI Leiden | NMI label prop. | Q planted | Q Louvain | Q Leiden | Q label prop. | Communities |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.100 | 1.000 | 1.000 | 1.000 | 0.830 | 0.830 | 0.830 | 0.830 | 20 / 20 / 20 / 20 |
| 0.2 | 0.200 | 1.000 | 1.000 | 1.000 | 0.733 | 0.733 | 0.733 | 0.733 | 20 / 20 / 20 / 20 |
| 0.3 | 0.300 | 1.000 | 1.000 | 1.000 | 0.635 | 0.635 | 0.635 | 0.635 | 20 / 20 / 20 / 20 |
| 0.4 | 0.400 | 1.000 | 1.000 | 1.000 | 0.536 | 0.536 | 0.536 | 0.536 | 20 / 20 / 20 / 20 |
| 0.5 | 0.500 | 0.966 | 0.986 | 0.990 | 0.436 | 0.427 | 0.431 | 0.428 | 20 / 18 / 20 / 21 |
| 0.6 | 0.600 | 0.799 | 0.850 | 0.000 | 0.336 | 0.309 | 0.316 | 0.000 | 20 / 15 / 16 / 1 |
| 0.7 | 0.700 | 0.309 | 0.320 | 0.000 | 0.237 | 0.221 | 0.222 | 0.000 | 20 / 12 / 14 / 1 |
| 0.8 | 0.800 | 0.117 | 0.116 | 0.000 | 0.136 | 0.199 | 0.199 | 0.000 | 20 / 12 / 13 / 1 |

* The graphs have 1,000 nodes and about 9,710 edges each: a mean degree of 19.4.
* Louvain and Leiden find the planted communities exactly up to `mu` 0.4, and Leiden
  nearly at 0.5. From 0.5 they merge some; Leiden's modularity is at or above Louvain's
  in every row. At 0.8 the planted communities are no longer the partition of highest
  modularity (0.136 against 0.199), and NMI falls to about 0.
* Moving by colour rather than one node at a time in node-id order changed these rows from
  `mu` 0.5: lower at 0.5 and 0.6 (Louvain NMI 1.000 and 0.899 before), higher at 0.7 and
  0.8 (0.271 and 0.074 before). Over seeds 1 to 3 at this size, and over 10,000 and
  100,000 nodes up to `mu` 0.7 (14 graphs, `--maxk 100 --maxc 500` and `--maxc 1000`),
  the mean modularity is the same to 0.0001 and the mean NMI is within 0.001; on the
  larger graphs it is at or above the earlier result in most rows.
* Label propagation finds the planted communities up to `mu` 0.4, and nearly at 0.5
  (21 communities, NMI 0.990). From 0.6 it ends in one community.
* With one tie order for every node (the smallest label first), label propagation lost
  communities from `mu` 0.2 and ended in one community from 0.5. The labels that order
  favours win ties everywhere and spread across communities in the first iteration; the
  per-node order of `randomSeed` avoids that.
* WCC finds one component at every `mu`, so its NMI and modularity are 0.

## Kernels in query plans

Read queries use the kernels by themselves when the cost model expects them to be cheaper
(counting what the export and columns would cost to build if they are not cached yet).
`EXPLAIN` shows the choice:

```text
Select
  KernelAggregate count(*), sum(c.id) over (a)-[:FOLLOWS]->()-[:FOLLOWS]->(c) (cpu; cost … vs … by rows)
    Start
```

Two shapes are recognized, each as the whole `MATCH … RETURN`:

* aggregates (`count(*)`, `count`, `sum`, `avg`, `min`, `max` of the first or last node)
  over a pattern of up to two single relationships, with labels, constant property maps,
  and `WHERE` tests of one node at a time (comparisons with constants or parameters,
  `IS [NOT] NULL`, labels, `AND`/`OR`/`NOT`);
* `ORDER BY n.prop [DESC] [SKIP s] LIMIT l` over one node pattern.

Results are identical to the row engine: the row plan stays in the plan as a fallback and
runs whenever the kernels cannot be exact (a property that is not a number; `sum`, `avg`,
`min`, `max` over non-integers or sums near 2^53, whose results depend on the order of
rows). Queries that write and statements in a `Transaction` always run on rows.
`Database::set_kernel_mode(KernelMode::Off | Auto | Always)` switches it;
`set_kernels` plugs in another backend; `kernel_stats()` counts runs and fallbacks.
On the `csrbench` graph, Cypher's two-hop sum drops from 14 s to 8 ms, the filtered
aggregate from 63 to 2.4 ms and `ORDER BY … LIMIT 10` from 68 to 3.3 ms (in memory).

## GPU kernels

The `gpu` feature adds `WgpuKernels` (crate `graphbuff-gpu`), a backend on
[wgpu](https://wgpu.rs): Vulkan, Direct3D 12 or Metal, whichever the machine has.

```bash
cargo run --release -p graphbuff-server --features gpu   # with gpu = true in [queries]
```

`gpu = true` in `[queries]` of the server's config file puts every database on the GPU backend; in code,
`DatabaseManager::set_kernels(graphbuff::gpu_kernels()?)` or `Database::set_kernels`.
`EXPLAIN` then shows `(wgpu; …)`. Every result is the CPU's exactly (PageRank, k-means
distances and k-NN similarities bit for bit).

| On the GPU | When |
|---|---|
| Walk counts (multi-hop aggregates, `walk` / `propagate`), BFS, weakly connected components, triangle counts | always |
| PageRank | on devices with 64-bit floats |
| Colouring (`algo.k1coloring`, and the colour classes of label propagation) | always |
| Core values (`algo.kcore`) | until 1,024 sweeps, then the CPU |
| Strongly connected components (`algo.scc`) | until 1,024 sweeps, then the CPU for the nodes left |
| Label propagation iterations | when the weights give exact sums (below); long rows vote on the CPU |
| Louvain and Leiden local moving (each colour's picks) | when the weights give exact sums (below); long rows and close gains on the CPU |
| k-means assignment (each Lloyd iteration of `algo.kmeans`) | 16 centroids or more (Euclidean), 48 or more (cosine); near ties on the CPU |
| k-NN scores (`algo.knn`, and the core distances of `algo.hdbscan`), batches of vectors against all, the next batch scored while the CPU picks the neighbours of one | always; candidates near the cut scored again on the CPU |

Filters, aggregates, Top-N, expansions, SLLPA, Louvain's
and Leiden's moves and aggregation, Leiden's refinement, k-means++ seeding, centroid
updates, `distanceFromCentroid`, silhouettes, the choice of k-NN neighbours, the HDBSCAN
spanning tree, hierarchy and cluster choice, modularity and conductance stay on the CPU,
as do kernels reading fewer than 262,144 relationships (`WgpuKernels::with_min_work`;
entries of the undirected view for colouring, core values and label propagation, and
vector values for k-means and k-NN) and any the device cannot hold;
after a device error the backend runs everything on the CPU.

* **Colouring**: the CPU's Jones–Plassmann rounds. The priorities (degree, the draw from
  `randomSeed`, the index) are computed on the CPU and uploaded. In each round, every node
  whose neighbours of higher priority all have colours takes the smallest colour none of
  them has. The colour does not depend on which round a node is coloured in, so the
  result is the CPU's greedy colouring.
* **Core values by h-index**: every node starts at its degree and takes the h-index of its
  neighbours' values (the largest `h` such that `h` of them have `h` or more) until no
  value changes (Lü et al., 2016). Values only decrease and never pass below the core
  value, and at a fixed point every node with value `k` or more has `k` neighbours that
  do too, so the fixed point is the core values: the CPU's peeling result. Degrees and
  neighbours are those of the CPU: self-loops do not count, and parallel relationships
  and the two directions count once (the undirected view has one entry per neighbour).
  Sweeps update in place and visit only nodes whose neighbours changed. A path converges
  about one node per sweep, so after 1,024 sweeps without convergence the CPU's peeling
  runs instead.
* **Strongly connected components**: forward–backward colouring with trimming, in
  rounds, over the nodes not yet in a component. Both directions give the same
  components, so every direction reads both layouts; `UNDIRECTED` runs the GPU's weakly
  connected components. A round:
  * Trim: a node with no predecessor or no successor among the nodes left (itself aside)
    is a component of its own; repeated until a sweep finds none.
  * Colour forward: each node takes the smallest node that reaches it, by minimum-label
    propagation with pointer jumping.
  * Colour backward: each node takes the smallest node of its colour that it reaches
    through nodes of that colour, the same way.
  * A node whose two colours are equal is in the component of that node, the smallest
    one there. So the ids are the CPU's.

  Each round finishes at least the component of the smallest node left. A path takes
  about a round, or a trim sweep, per node, so after 1,024 sweeps the CPU's Tarjan runs on
  the subgraph of the nodes left. The components found so far are whole, so the rest lie
  inside that subgraph.
* **Label propagation**: one dispatch per colour class; each node's vote depends only on
  the labels before its class. Ties are ranked with the CPU's 32-bit hash. The CPU adds each label's weights in `f64`, the GPU in
  whole numbers. So a call runs on the GPU only when every weight is a whole multiple of
  one unit 2^-s (s at most 60) and each node's weights add up to fewer than 2^32 units:
  every partial sum is then a multiple of 2^-s below 2^(32-s), exact on both sides, and
  both pick the same label. This holds for every unweighted view (a pair's weight counts
  its relationships) and for whole-number weights, and for weights such as 0.5 or 0.25.
  Weights such as 0.1, or sums too large, run the call on the CPU. A vote takes time
  quadratic in the row (each label is summed at its first entry), so rows of up to 64
  entries (`LP_NARROW`) vote an invocation each, from a copy of the row's labels and
  weights; rows of up to 1,024 (`LP_ROW`) a workgroup each, from the row in workgroup
  memory, with a reduction to the largest sum and then the highest rank (distinct labels
  have distinct ranks); and longer rows on the CPU, from the labels their neighbours have
  on the device.
* **Louvain local moving**: one submission per colour. The device holds the communities
  and the community degrees in whole units (as for label propagation; the call runs on the
  CPU unless the weights have such a unit and twice the total weight is below 2^32 units).
  Each node of the colour sums its weight to each neighbouring community exactly, as
  label propagation sums votes (rows of up to 64 entries an invocation each, up to 1,024 a
  workgroup each, longer on the CPU), and picks the best in `f32`:
  * Two choices of weights `w_a`, `w_b` and community degrees `d_a`, `d_b` differ in gain
    by `x = (w_a - w_b) - (d_a - d_b)·f` exactly, `f = gamma·k/2m` the CPU's factor. Equal
    inputs give equal gains on the CPU too: the smaller community wins, and staying is
    kept.
  * Otherwise the GPU computes `x` from the differences in `f32`, within
    `10^-6·(|Δw| + |Δd·f| + |x|)` of the exact value; the CPU's two `f64` gains are each
    within `2^-53·(w + 2d·f)` of theirs. When `|x|` exceeds both bounds together the
    comparison is the CPU's; otherwise the node is marked unsure.
  * The CPU reads the colour's picks back, decides the unsure nodes and the long rows
    again with its own arithmetic from the same state, and applies the moves (the gain
    re-check, the community degrees, the pass's gain). The moved nodes' communities and
    the changed degrees go to the device before the next colour.

  On the 200,000-node `gpubench` graph, 12 of 2.6 million picks on the GPU were unsure.
  Leiden's refinement draws from one random sequence in node order, and each draw depends
  on the merges before it, so it stays on the CPU.
* **k-means assignment**: the GPU finds each vector's best and second-best centroid in
  `f32`. With `u = 2^-24`, `γ(t) = t·u / (1 - t·u)`, `d` dimensions, `|v|` the vector's
  norm, `C` the largest centroid norm and `A = 2^-120·(d + 1)·(1 + |v| + C)` (for devices
  that flush subnormal numbers to zero), each of the vector's scores on the GPU is within
  `E` of the CPU's:
  * cosine (dot products, both sides in `f32`, in any order): `E = 2γ(d)·|v|·C + A`;
  * Euclidean (squared distances, the CPU in `f64`), for a GPU score `s`:
    `E(s) = 2γ(d + 2)·(s + A) + A`.

  The GPU's best centroid is kept when its score, moved by `E` towards the second-best,
  is still strictly nearer than the second-best moved by `E` the other way: the CPU then
  finds it nearest, alone. Every other vector is assigned again on the CPU, with the
  CPU's arithmetic, and every distance is computed on the CPU. Vectors with a NaN or an
  infinity, or with `(max |v| + C)²` of 10^30 or more, run the call on the CPU.

  Besides the GPU's pass, a call costs one pass over every vector value on the host (the
  values column by column for the shader, the norms, the distances), while the CPU's own
  assignment costs a pass per centroid. So with fewer than 16 centroids (Euclidean) or 48
  (cosine, whose `f32` dot product the CPU computes about three times as fast) the call
  runs on the CPU (`KMEANS_MIN_CENTROIDS`), unless `with_min_work(0)` sends every kernel
  to the GPU.

* **k-NN scores**: per node, one `vector_scores` call scores its vector against every
  vector in `f32`, within the bound `VectorScores::error_bound` gives (as for the vector
  indexes' exact search). With `e` that bound and `t` the `topK`-th highest similarity
  among the GPU's scores, the CPU scores again, in its own arithmetic, every other node
  whose GPU similarity is at least `t - 2e` and at least `similarityCutoff - e`: every
  node among the exact `topK` passes, so selecting from the CPU's scores gives the CPU's
  result. The similarity moves by at most as much as the score, so `e` holds for it too.

`gpubench` (`cargo run --release -p graphbuff --features gpu --example gpubench`) times
each of these kernels and procedures on both backends and checks their results equal. On
a Radeon RX 5700 XT against 4 CPU threads, 13 million relationships: three-hop walk counts
180 → 19 ms, BFS 510 → 21 ms, PageRank (20 iterations) 1,293 → 557 ms, Cypher's two-hop
`count(*)` 154 → 31 ms.

On Windows with the GNU toolchain (`x86_64-pc-windows-gnu`), wgpu's Windows bindings need
an import-library tool and a linker that reads LLVM import libraries: put a copy of
`llvm-ar.exe` named `dlltool.exe` first on `PATH` (it is in rustup's `llvm-tools`
component), and link with the bundled `rust-lld`:

```bash
RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld" cargo build --release -p graphbuff-server --features gpu
```

The MSVC toolchain and other platforms need nothing extra.
