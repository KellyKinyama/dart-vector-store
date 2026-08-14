/// FAISS-in-Dart — a pure-Dart port of the core concepts from the
/// [FAISS wiki](https://github.com/facebookresearch/faiss/wiki/).
///
/// See the individual index classes for details:
///  * [IndexFlat] — exact brute-force ground truth
///  * [IndexIDMap] — user-assigned ids
///  * [IndexIVFFlat] — cell-probe partitioning
///  * [IndexPQ] / [ProductQuantizer] — product quantization + ADC
///  * [IndexIVFPQ] — IVFADC (IVF + PQ-encoded residuals)
///  * [IndexLSH] — sign-projection binary index
///  * [IndexHNSWFlat] — hierarchical navigable small world graph
///  * [IndexScalarQuantizer] — 8-bit per-dim compression
///
/// Build one via constructor or the FAISS-style [indexFactory].
library;

export 'src/factory.dart';
export 'src/flat.dart';
export 'src/hnsw.dart';
export 'src/index.dart';
export 'src/ivf.dart';
export 'src/ivfpq.dart';
export 'src/kmeans.dart';
export 'src/lsh.dart';
export 'src/metric.dart';
export 'src/pq.dart';
export 'src/preprocess.dart';
export 'src/scalar_quantizer.dart';
export 'src/text/hashed_encoder.dart';
