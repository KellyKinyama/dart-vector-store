import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import 'index.dart';
import 'metric.dart';

/// Hierarchical Navigable Small World graph — the FAISS
/// `IndexHNSWFlat`.
///
/// Vectors are stored flat (like [IndexFlat]) but layered on top is a
/// multi-level small-world graph:
///  * Level 0 holds every node with up to `2*M` neighbors.
///  * Higher levels hold exponentially fewer nodes with up to `M`
///    neighbors each, forming a coarse routing structure.
///
/// Search greedily descends from an entry point at the top layer,
/// switching to a beam-search of width [efSearch] at level 0.
///
/// Parameters mirror FAISS:
///  * [M] — max neighbours per node above level 0. Larger = better
///    recall, more memory.
///  * [efConstruction] — build-time beam width. Larger = better graph,
///    slower build.
///  * [efSearch] — query-time beam width. Tunable per query.
class IndexHNSWFlat extends Index {
  IndexHNSWFlat(
    this._d, {
    this.M = 16,
    this.efConstruction = 40,
    this.efSearch = 16,
    int seed = 1234,
    Metric metric = Metric.l2,
  }) : _metric = metric,
       _m0 = M * 2,
       _mL = 1.0 / math.log(M.toDouble()),
       _rng = math.Random(seed);

  final int _d;
  final Metric _metric;
  final int M;
  final int _m0;
  int efConstruction;
  int efSearch;

  final double _mL;
  final math.Random _rng;

  Float32List _store = Float32List(0);
  int _n = 0;
  int _entry = -1;
  int _topLayer = -1;

  /// For each node: its assigned max level.
  final List<int> _nodeLevel = <int>[];

  /// Adjacency: `_links[node][level]` = list of neighbor ids.
  final List<List<List<int>>> _links = <List<List<int>>>[];

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => _metric;
  @override
  bool get isTrained => true;

  @override
  void train(Float32List xs) {
    /* graph is data-driven, no training */
  }

  double _distTo(int a, int b) {
    return distance(
      _metric,
      _store,
      _store,
      _d,
      aOffset: a * _d,
      bOffset: b * _d,
    );
  }

  double _distQ(Float32List q, int qOff, int b) {
    return distance(_metric, q, _store, _d, aOffset: qOff, bOffset: b * _d);
  }

  int _randomLevel() {
    // Malkov & Yashunin Algorithm 1: floor(-ln(U) * mL).
    var u = _rng.nextDouble();
    if (u < 1e-12) u = 1e-12;
    return (-math.log(u) * _mL).floor();
  }

  int _maxLinksAt(int level) => level == 0 ? _m0 : M;

  @override
  void add(Float32List xs) {
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final need = (_n + n) * _d;
    if (need > _store.length) {
      var cap = _store.length == 0 ? 16 * _d : _store.length;
      while (cap < need) {
        cap *= 2;
      }
      final grown = Float32List(cap);
      grown.setRange(0, _n * _d, _store);
      _store = grown;
    }
    _store.setRange(_n * _d, need, xs);
    for (var i = 0; i < n; i++) {
      _insertOne(_n + i);
    }
    _n += n;
  }

  void _insertOne(int nodeId) {
    final level = _randomLevel();
    _nodeLevel.add(level);
    _links.add(List<List<int>>.generate(level + 1, (_) => <int>[]));

    if (_entry < 0) {
      _entry = nodeId;
      _topLayer = level;
      return;
    }

    var cur = _entry;
    // Greedy descent (ef=1) from top layer down to level+1.
    for (var lc = _topLayer; lc > level; lc--) {
      cur = _greedySearch(nodeId, cur, lc);
    }
    // Level-by-level insertion with beam-search of ef=efConstruction.
    for (var lc = math.min(level, _topLayer); lc >= 0; lc--) {
      final candidates = _searchLayer(
        _store,
        nodeId * _d,
        cur,
        efConstruction,
        lc,
        useNodeAsQuery: true,
        nodeId: nodeId,
      );
      // FAISS-style neighbour selection heuristic.
      final selected = _selectNeighborsHeuristic(
        candidates,
        _maxLinksAt(lc),
        forNodeId: nodeId,
        useNodeAsQuery: true,
      ).toList();
      _links[nodeId][lc] = selected;
      // Bi-directional connect and possibly prune neighbours.
      for (final nb in selected) {
        final nbLinks = _links[nb][lc];
        nbLinks.add(nodeId);
        final maxL = _maxLinksAt(lc);
        if (nbLinks.length > maxL) {
          // Build (dist, id) candidate list for nb and re-select.
          final cand = <(double, int)>[
            for (final v in nbLinks) (_distTo(nb, v), v),
          ];
          final trimmed = _selectNeighborsHeuristic(
            cand,
            maxL,
            forNodeId: nb,
            useNodeAsQuery: false,
          );
          _links[nb][lc]
            ..clear()
            ..addAll(trimmed);
        }
      }
      cur = _closestOf(candidates);
    }

    if (level > _topLayer) {
      _topLayer = level;
      _entry = nodeId;
    }
  }

  int _closestOf(List<(double, int)> cs) {
    var best = cs.first;
    for (final c in cs) {
      if (c.$1 < best.$1) best = c;
    }
    return best.$2;
  }

  /// Greedy ef=1 hill-climb on layer [layer] starting from [entry],
  /// moving to any neighbour closer to node [target].
  int _greedySearch(int target, int entry, int layer) {
    var cur = entry;
    var curD = _distTo(target, cur);
    var improved = true;
    while (improved) {
      improved = false;
      final nbrs = _links[cur][layer];
      for (final nb in nbrs) {
        final di = _distTo(target, nb);
        if (di < curD) {
          curD = di;
          cur = nb;
          improved = true;
        }
      }
    }
    return cur;
  }

  /// Malkov & Yashunin Algorithm 2 — searchLayer.
  ///
  /// Runs a bounded beam search on layer [layer] starting from
  /// [entry]. Returns up to [ef] (dist, id) pairs.
  ///
  /// When [useNodeAsQuery] is true, distances are computed against
  /// the DB vector at row [nodeId] (used during graph construction).
  /// Otherwise the query buffer at `q[qOff..+d]` is used.
  List<(double, int)> _searchLayer(
    Float32List q,
    int qOff,
    int entry,
    int ef,
    int layer, {
    bool useNodeAsQuery = false,
    int nodeId = -1,
  }) {
    final visited = HashSet<int>();
    visited.add(entry);
    double distOf(int id) =>
        useNodeAsQuery ? _distTo(nodeId, id) : _distQ(q, qOff, id);

    final startD = distOf(entry);
    // Candidate queue (min-heap by distance) as a sorted list.
    final candidates = <(double, int)>[(startD, entry)];
    // Result set W (we keep at most ef; furthest is the "worst").
    final w = <(double, int)>[(startD, entry)];

    while (candidates.isNotEmpty) {
      // Pop nearest candidate.
      var bestIdx = 0;
      for (var i = 1; i < candidates.length; i++) {
        if (candidates[i].$1 < candidates[bestIdx].$1) bestIdx = i;
      }
      final cur = candidates.removeAt(bestIdx);
      // Worst of W.
      var worst = w.first;
      for (final e in w) {
        if (e.$1 > worst.$1) worst = e;
      }
      if (cur.$1 > worst.$1 && w.length >= ef) break;
      final nbrs = _links[cur.$2][layer];
      for (final nb in nbrs) {
        if (!visited.add(nb)) continue;
        final di = distOf(nb);
        // Recompute worst on demand — cheap for small ef.
        var wWorst = w.first;
        for (final e in w) {
          if (e.$1 > wWorst.$1) wWorst = e;
        }
        if (di < wWorst.$1 || w.length < ef) {
          candidates.add((di, nb));
          w.add((di, nb));
          if (w.length > ef) {
            // Drop the worst.
            var worstIdx = 0;
            for (var i = 1; i < w.length; i++) {
              if (w[i].$1 > w[worstIdx].$1) worstIdx = i;
            }
            w.removeAt(worstIdx);
          }
        }
      }
    }
    return w;
  }

  /// Malkov & Yashunin Algorithm 4 (with `keepPrunedConnections=true`).
  ///
  /// Picks up to [maxN] neighbours from [candidates] that are all
  /// closer to the target than to each other (diversifies), falling
  /// back to nearest-first fillers if fewer than [maxN] pass the test.
  Iterable<int> _selectNeighborsHeuristic(
    List<(double, int)> candidates,
    int maxN, {
    required int forNodeId,
    required bool useNodeAsQuery,
  }) {
    if (candidates.length <= maxN) {
      final sorted = List<(double, int)>.from(candidates)
        ..sort((a, b) => a.$1.compareTo(b.$1));
      return sorted.map((e) => e.$2);
    }
    final working = List<(double, int)>.from(candidates)
      ..sort((a, b) => a.$1.compareTo(b.$1));
    final result = <(double, int)>[];
    final discarded = <(double, int)>[];
    for (final e in working) {
      if (result.length >= maxN) break;
      var good = true;
      for (final r in result) {
        // dist(e, r) — always metric between two DB vectors.
        final der = _distTo(e.$2, r.$2);
        if (der < e.$1) {
          good = false;
          break;
        }
      }
      if (good) {
        result.add(e);
      } else {
        discarded.add(e);
      }
    }
    // keepPrunedConnections: fill to maxN with best of discarded.
    var i = 0;
    while (result.length < maxN && i < discarded.length) {
      result.add(discarded[i++]);
    }
    return result.map((e) => e.$2);
  }

  @override
  SearchResult search(Float32List queries, int k) {
    checkVectorLength(queries, what: 'queries');
    if (k <= 0) throw ArgumentError.value(k, 'k', 'must be > 0');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    if (_n == 0) return SearchResult(nq, k, dists, labs);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      var cur = _entry;
      // Greedy descent through upper layers.
      for (var lc = _topLayer; lc > 0; lc--) {
        var curD = _distQ(queries, qOff, cur);
        var improved = true;
        while (improved) {
          improved = false;
          if (lc >= _links[cur].length) break;
          for (final nb in _links[cur][lc]) {
            final di = _distQ(queries, qOff, nb);
            if (di < curD) {
              curD = di;
              cur = nb;
              improved = true;
            }
          }
        }
      }
      final ef = math.max(k, efSearch);
      final w = _searchLayer(queries, qOff, cur, ef, 0);
      w.sort((a, b) => a.$1.compareTo(b.$1));
      final base = q * k;
      final ks = math.min(k, w.length);
      for (var i = 0; i < ks; i++) {
        dists[base + i] = w[i].$1;
        labs[base + i] = w[i].$2;
      }
    }
    return SearchResult(nq, k, dists, labs);
  }

  @override
  RangeSearchResult rangeSearch(Float32List queries, double radius) {
    // HNSW doesn't natively support radius search. We fall back to
    // pulling a large-ef neighbourhood and filtering — approximate.
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    for (var q = 0; q < nq; q++) {
      if (_n > 0) {
        var cur = _entry;
        for (var lc = _topLayer; lc > 0; lc--) {
          var curD = _distQ(queries, q * _d, cur);
          var improved = true;
          while (improved) {
            improved = false;
            if (lc >= _links[cur].length) break;
            for (final nb in _links[cur][lc]) {
              final di = _distQ(queries, q * _d, nb);
              if (di < curD) {
                curD = di;
                cur = nb;
                improved = true;
              }
            }
          }
        }
        final w = _searchLayer(queries, q * _d, cur, math.max(efSearch, 64), 0);
        for (final e in w) {
          if (e.$1 <= radius) {
            labsBuf.add(e.$2);
            distsBuf.add(e.$1);
          }
        }
      }
      lims[q + 1] = labsBuf.length;
    }
    return RangeSearchResult(
      nq,
      lims,
      Float32List.fromList(distsBuf),
      Int32List.fromList(labsBuf),
    );
  }

  @override
  void reset() {
    _store = Float32List(0);
    _n = 0;
    _entry = -1;
    _topLayer = -1;
    _nodeLevel.clear();
    _links.clear();
  }
}
