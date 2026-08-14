import 'flat.dart';
import 'hnsw.dart';
import 'index.dart';
import 'ivf.dart';
import 'ivfpq.dart';
import 'lsh.dart';
import 'metric.dart';
import 'pq.dart';
import 'scalar_quantizer.dart';

/// FAISS-style factory: build an [Index] from a compact description.
///
/// Supported grammar (subset of the FAISS `index_factory`):
///
///  * `"Flat"` — [IndexFlat]
///  * `"IVF<n>,Flat"` — [IndexIVFFlat] with `nlist=n`
///  * `"IVF<n>,PQ<m>"` (or `"IVF<n>,PQ<m>x8"`) — [IndexIVFPQ]
///  * `"PQ<m>"` (or `"PQ<m>x8"`) — [IndexPQ]
///  * `"LSH<nbits>"` — [IndexLSH]
///  * `"HNSW<M>"` — [IndexHNSWFlat]
///  * `"SQ8"` — [IndexScalarQuantizer]
///  * `"IDMap,<inner>"` — wraps any of the above in [IndexIDMap]
///
/// [d] is the vector dimensionality; [metric] the search metric.
Index indexFactory(int d, String description, {Metric metric = Metric.l2}) {
  final desc = description.trim();
  if (desc.startsWith('IDMap,')) {
    return IndexIDMap(
      indexFactory(d, desc.substring('IDMap,'.length), metric: metric),
    );
  }
  // Composite "coarse,fine".
  final comma = desc.indexOf(',');
  if (comma > 0) {
    final coarse = desc.substring(0, comma);
    final fine = desc.substring(comma + 1);
    final nlist = _match(coarse, RegExp(r'^IVF(\d+)$'));
    if (nlist == null) {
      throw ArgumentError('unsupported coarse quantizer: $coarse');
    }
    if (fine == 'Flat') {
      return IndexIVFFlat(d, nlist: nlist, metric: metric);
    }
    final mMatch = RegExp(r'^PQ(\d+)(?:x(\d+))?$').firstMatch(fine);
    if (mMatch != null) {
      final m = int.parse(mMatch.group(1)!);
      final nbits = int.parse(mMatch.group(2) ?? '8');
      return IndexIVFPQ(d, nlist: nlist, m: m, nbits: nbits);
    }
    throw ArgumentError('unsupported fine quantizer: $fine');
  }
  // Atomic descriptors.
  if (desc == 'Flat') return IndexFlat(d, metric: metric);
  if (desc == 'SQ8') return IndexScalarQuantizer(d);
  final pq = RegExp(r'^PQ(\d+)(?:x(\d+))?$').firstMatch(desc);
  if (pq != null) {
    final m = int.parse(pq.group(1)!);
    final nbits = int.parse(pq.group(2) ?? '8');
    return IndexPQ(d, m: m, nbits: nbits);
  }
  final lsh = _match(desc, RegExp(r'^LSH(\d+)$'));
  if (lsh != null) return IndexLSH(d, nbits: lsh);
  final hnsw = _match(desc, RegExp(r'^HNSW(\d+)$'));
  if (hnsw != null) return IndexHNSWFlat(d, M: hnsw, metric: metric);
  throw ArgumentError('unrecognized index description: "$description"');
}

int? _match(String s, RegExp re) {
  final m = re.firstMatch(s);
  return m == null ? null : int.parse(m.group(1)!);
}
