/// Chapter 11 — Full RAG pipeline: chunking, IDMap, index choice.
///
/// See `docs/11-rag.md`.
///
///  * PROBLEM: real documents are longer than a sentence. If you
///    embed the whole doc as one vector, the top-k results are
///    "which document is vaguely on-topic", not "which paragraph
///    actually answers the question".
///  * SOLUTION: chunk each document into passages, embed each
///    chunk separately, tag every chunk with its parent-doc id so
///    you can aggregate at query time. This is the standard
///    production recipe.
library;

import 'package:dart_vector_store/dart_vector_store.dart';

class Doc {
  Doc(this.id, this.title, this.body);
  final String id;
  final String title;
  final String body;
}

class Chunk {
  Chunk(this.id, this.docId, this.text);
  final int id;
  final String docId;
  final String text;
}

/// Split a body of prose into ~sentence-sized chunks.
List<String> splitIntoSentences(String body) {
  return body
      .split(RegExp(r'(?<=[.!?])\s+'))
      .map((s) => s.trim())
      .where((s) => s.length > 3)
      .toList();
}

void main() {
  // 1. A corpus of small documents.
  final docs = <Doc>[
    Doc(
      'D1',
      'Cats',
      'Cats are small carnivorous mammals. Domestic cats are often '
          'kept as pets. Their retractable claws and keen night '
          'vision make them efficient hunters.',
    ),
    Doc(
      'D2',
      'Dogs',
      'Dogs are loyal domestic animals. They descend from wolves '
          'domesticated tens of thousands of years ago. Most breeds '
          'are highly social and thrive on companionship.',
    ),
    Doc(
      'D3',
      'Airplanes',
      'Airplanes fly because their wings generate lift. Lift arises '
          'from the pressure difference above and below the wing as '
          'it moves through the air. Jet engines provide the forward '
          'thrust to keep the wing moving fast enough for lift to '
          'exceed weight.',
    ),
    Doc(
      'D4',
      'Coffee',
      'Coffee is brewed from roasted coffee beans. It contains '
          'caffeine, a mild central-nervous-system stimulant that '
          'reduces perceived fatigue and improves alertness.',
    ),
    Doc(
      'D5',
      'Dart',
      'Dart is a programming language optimized for building user '
          'interfaces. It compiles to native code on mobile and '
          'desktop, and to JavaScript on the web. Flutter uses Dart.',
    ),
  ];

  // 2. Chunk every document.
  final chunks = <Chunk>[];
  var next = 0;
  for (final doc in docs) {
    for (final sent in splitIntoSentences(doc.body)) {
      chunks.add(Chunk(next++, doc.id, sent));
    }
  }
  print(
    'Chunked ${docs.length} documents into '
    '${chunks.length} passages.\n',
  );

  // 3. Encode every chunk.
  final encoder = HashedBagEncoder(dim: 512, ngram: 2);
  final chunkVecs = encoder.encodeBatch([for (final c in chunks) c.text]);

  // 4. Index them. IDMap lets us store chunk ids that survive
  //    through search — no manual bookkeeping array.
  final index = IndexIDMap(IndexFlat(encoder.dim, metric: Metric.innerProduct));
  index.addWithIds(chunkVecs, [for (final c in chunks) c.id]);

  // 5. Query helpers — retrieve top-k chunks, then also group them
  //    by parent doc for a "which documents are relevant" view.
  final chunkById = {for (final c in chunks) c.id: c};

  void answer(String question, int k) {
    final q = encoder.encode(question);
    final r = index.search(q, k);

    print('Q: $question');
    print('  Top-$k passages (chunk-level):');
    for (var i = 0; i < r.k; i++) {
      final id = r.labels[i];
      if (id < 0) break;
      final c = chunkById[id]!;
      final s = r.distances[i];
      print(
        '    [${s.toStringAsFixed(3)}] '
        '(${c.docId}) ${c.text}',
      );
    }

    // Aggregate to doc level: max chunk score per doc.
    final docBest = <String, double>{};
    for (var i = 0; i < r.k; i++) {
      final id = r.labels[i];
      if (id < 0) break;
      final c = chunkById[id]!;
      final prev = docBest[c.docId];
      if (prev == null || r.distances[i] > prev) {
        docBest[c.docId] = r.distances[i];
      }
    }
    final docsRanked = docBest.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    print('  Documents ranked by best-chunk score:');
    for (final e in docsRanked) {
      final title = docs.firstWhere((d) => d.id == e.key).title;
      print('    [${e.value.toStringAsFixed(3)}] ${e.key} — $title');
    }
    print('');
  }

  answer('how do wings generate lift', 3);
  answer('what does caffeine do', 3);
  answer('is dart a language for mobile apps', 3);
  answer('a pet for the house', 3);

  // 6. Swapping indexes is one line — the surrounding pipeline is
  //    the same. Uncomment to try:
  //
  //   final approx = IndexIDMap(
  //     indexFactory(encoder.dim, 'HNSW32',
  //         metric: Metric.innerProduct) as Index,
  //   );
  //   approx.addWithIds(chunkVecs, [for (final c in chunks) c.id]);
  //
  // Retrieval quality is decided by the *encoder* first, then by
  // the *index accuracy*, then by *reranking*. For real RAG,
  // upgrading the encoder is almost always the biggest win.
  print(
    '(Tip: to swap in an approximate index, replace IndexFlat with '
    '`indexFactory(encoder.dim, "HNSW32", metric: Metric.innerProduct)`'
    ' — nothing else changes.)',
  );
}
