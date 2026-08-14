/// Chapter 11 — RAG basics: the shortest possible retrieval pipeline.
///
/// See `docs/11-rag.md`.
///
///  * PROBLEM: an LLM only knows what it was trained on. Ask it about
///    your private notes / product manual / codebase and it either
///    admits ignorance or makes something up.
///  * SOLUTION: retrieve the most relevant snippets from your data
///    with a vector search, then let the LLM answer using only those.
///    This example does the RETRIEVAL half end-to-end.
library;

import 'package:dart_vector_store/dart_vector_store.dart';

void main() {
  // 1. Your "corpus" — a handful of factual sentences.
  final corpus = <String>[
    'Cats are small carnivorous mammals often kept as pets.',
    'Dogs are loyal domestic animals descended from wolves.',
    'Airplanes fly because their wings generate lift as air flows over them.',
    'The Eiffel Tower is a wrought-iron lattice tower in Paris, France.',
    'The Great Wall of China stretches over 21,000 kilometres.',
    'Photosynthesis lets plants turn sunlight into chemical energy.',
    'Python is a high-level programming language known for readable code.',
    'Dart is a language optimized for building user interfaces.',
    'Coffee contains caffeine, a mild stimulant of the central nervous system.',
    'The moon influences ocean tides through its gravitational pull.',
  ];

  // 2. An encoder: text → Float32 vector.
  //    HashedBagEncoder is a lexical, network-free baseline. Swap it
  //    for a real embedding model to get semantic behaviour.
  final encoder = HashedBagEncoder(dim: 1024, ngram: 2);
  final vectors = encoder.encodeBatch(corpus);

  // 3. A vector index. Unit-norm vectors + Metric.innerProduct
  //    = cosine similarity.
  final index = IndexFlat(encoder.dim, metric: Metric.innerProduct);
  index.add(vectors);

  print('== RAG in ~15 lines of business logic =====================');
  print('Indexed ${corpus.length} passages of dim ${encoder.dim}.');
  print('');

  final questions = <String>[
    'How do planes stay in the air?',
    'Which programming language should I use for a Flutter app?',
    'What is the tallest tower in Paris?',
    'How do plants make food?',
  ];

  for (final q in questions) {
    print('Q: $q');
    final queryVec = encoder.encode(q);
    final r = index.search(queryVec, 3);
    for (var i = 0; i < r.k; i++) {
      final id = r.labels[i];
      if (id < 0) break;
      final score = r.distances[i];
      print('  [${score.toStringAsFixed(3)}]  ${corpus[id]}');
    }
    print('');
  }

  print('== What would happen next in a real app ===================');
  print('You would take the top passages and paste them into an LLM');
  print('prompt like:');
  print('');
  print('  "Answer the question using ONLY the passages below.');
  print('   Passages:');
  print('   1. <passage 1>');
  print('   2. <passage 2>');
  print('   ...');
  print('   Question: <user question>"');
  print('');
  print('That is it — retrieval is the interesting engineering part.');
  print('The LLM is a plug-in on the end.');
  print('');
  print('== Notice what LEXICAL retrieval cannot do ================');
  print('The "Flutter app" query ranked Python above Dart, because');
  print('the Python sentence literally contains the phrase');
  print('"programming language" — a strong lexical match — while the');
  print('Dart sentence does not mention Flutter at all. A semantic');
  print('embedding model would know Flutter → Dart. That gap is');
  print('exactly why real RAG systems use neural embeddings; drop one');
  print('in by implementing TextEncoder and every other line stays.');
}
