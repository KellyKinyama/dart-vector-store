# 8. Graph search — HNSW

Runnable example: [`bin/example_08_hnsw_graph.dart`](../bin/example_08_hnsw_graph.dart)

## The problem

IVF is fast but its cell boundaries are hard walls — if the true NN
lives across the boundary you have to raise `nprobe` a lot.

Is there an index that **navigates** to the query location, without
partitioning the space into boxes at all?

## The idea: build a graph, walk it

**HNSW** (Hierarchical Navigable Small World) — Malkov & Yashunin,
2016 — is the current state of the art for *in-memory* ANN. The idea:

1. Store every vector as a **node** in a graph.
2. Connect each node to its `M` closest neighbours (its
   *neighbourhood*).
3. To search: start at some node, greedily walk to the neighbour
   closest to the query, repeat until no neighbour is closer.

That's already a lot better than random. The clever bit is what
"hierarchical" adds.

## The hierarchy

Every node is assigned to a random **level** — level 0 for most
nodes, level 1 for ~1/M of them, level 2 for ~1/M² of them, and so
on. Higher levels are sparser and act as "highways":

```
level 2 (few nodes, long edges)     ○ ─── ─── ─── ○
                                    │             │
level 1 (some nodes)               ○─○───○───○───○
                                   │ │   │   │   │
level 0 (every node, short edges)  ●●●●●●●●●●●●●●●
```

Search proceeds top-down:

1. At the top level, greedy-walk from a fixed entry point until you
   can't get closer.
2. Drop down a level. Continue greedy-walking from where you
   stopped.
3. When you reach level 0, do a **beam search** of width `efSearch`
   — track the `efSearch` best candidates found so far, expand from
   the best not-yet-expanded, stop when no improvement.

The upper levels get you into the right **region** in a handful of
hops, and the level-0 beam search polishes the top-k.

## The three knobs

| Knob             | Meaning                              | Bigger →         |
|------------------|--------------------------------------|------------------|
| `M`              | Max neighbours per node (upper lvls) | more recall, more memory, slower build |
| `efConstruction` | Beam width during **build**          | better graph, slower build |
| `efSearch`       | Beam width during **query**          | more recall, slower search |

**FAISS defaults**: `M = 32`, `efConstruction = 40`, `efSearch = 16`.
Typical production tuning: `M = 32`, `efConstruction = 200`,
`efSearch = 64-200` depending on your latency budget.

## In this library

```dart
final hnsw = IndexHNSWFlat(d,
    M: 32, efConstruction: 200, efSearch: 64,
)..add(xb);       // no train step
hnsw.efSearch = 128;         // tune per query later
final r = hnsw.search(xq, k: 10);
```

Notes and limitations:

* **No `train()`** — the graph is data-driven.
* **No removal** — deleting a node would destroy the graph
  invariant. This mirrors FAISS.
* **Uses flat storage** — vectors are stored uncompressed. For the
  compressed variants (`IndexHNSWPQ`, `IndexHNSWSQ`) you'd need to
  extend the class.
* **Range search** on HNSW is approximate — this library falls back
  to a wide-beam k-NN and filters by radius.

## When to reach for HNSW

* You want the highest recall among approximate indexes.
* Latency budget: milliseconds per query.
* Memory budget: OK with storing raw vectors + graph edges.

**Not** the right choice if:
* You have billions of vectors (memory blows up).
* Your dataset is highly dynamic (rebuild needed on deletion).
* You need range queries with strong guarantees.

## What you'll see in the example

The example measures **recall@10** at four `(M, efConstruction,
efSearch)` operating points and shows the classic sweep:

* `M=16, ef=32`: fast to build, moderate recall.
* `M=32, ef=200`: near-perfect recall, longer build.

## Next

[Chapter 9 — index factory & user ids →](09-factory-and-idmap.md)
