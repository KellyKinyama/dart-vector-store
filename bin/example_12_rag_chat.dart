/// Chapter 11 — Simulated RAG chatbot: with-RAG vs no-RAG, side by side.
///
/// See `docs/11-rag.md`.
///
///  * PROBLEM: without retrieval, an LLM answers from what it
///    memorised at training time — which for private / recent /
///    company-specific data is exactly nothing. It hallucinates.
///  * SOLUTION: for every user turn, retrieve the top-k relevant
///    passages first and stuff them into the prompt. This example
///    simulates both sides so you can *see* the contrast.
library;

import 'package:dart_vector_store/dart_vector_store.dart';

/// A tiny fake "LLM" so this example runs offline.
///
/// Real code would call OpenAI / Ollama / Claude / etc. Here we do a
/// deterministic string-composition: with context we quote the top
/// passage; without context we return a hedge.
String pretendLLM({required String question, List<String>? context}) {
  if (context == null || context.isEmpty) {
    return "I don't have information about that — my training data "
        "doesn't cover your private documents.";
  }
  return 'Based on your documents: ${context.first}';
}

void main() {
  // Pretend this is your company handbook or product docs.
  final corpus = <String>[
    'Company holidays in 2026 are: Jan 1, May 25, Jul 4, Nov 26, Dec 25.',
    'Employees may work from home up to 3 days per week with manager approval.',
    'The office is located at 500 Innovation Drive, San Jose, CA.',
    'Expense reports must be submitted within 30 days of travel completion.',
    'Health insurance is provided by BlueCorp — see intranet for policy details.',
    'The support hotline is (555) 010-2088, staffed Monday to Friday, 9am-6pm.',
    'New hires get 15 days of paid time off in their first year.',
    'All laptops must be encrypted using FileVault before storing customer data.',
  ];

  final encoder = HashedBagEncoder(dim: 1024, ngram: 2);
  final vectors = encoder.encodeBatch(corpus);
  final index = IndexFlat(encoder.dim, metric: Metric.innerProduct)
    ..add(vectors);

  // A "conversation" — questions a new employee might ask.
  final userTurns = <String>[
    'how many days can I work from home?',
    'when do we get Thanksgiving off?',
    'who do I call for tech support?',
    'how much PTO in my first year?',
  ];

  for (final q in userTurns) {
    print('👤 USER: $q');
    print('');

    // --- No-RAG (baseline) --------------------------------------
    final naive = pretendLLM(question: q);
    print('🤖 LLM (no RAG):');
    print('   $naive');
    print('');

    // --- With RAG -----------------------------------------------
    final qVec = encoder.encode(q);
    final r = index.search(qVec, 2);
    final retrieved = <String>[
      for (var i = 0; i < r.k; i++)
        if (r.labels[i] >= 0) corpus[r.labels[i]],
    ];
    print('🔎 Retrieved passages (top ${retrieved.length}):');
    for (var i = 0; i < r.k; i++) {
      final id = r.labels[i];
      if (id < 0) break;
      print('   [${r.distances[i].toStringAsFixed(3)}]  ${corpus[id]}');
    }
    final augmented = pretendLLM(question: q, context: retrieved);
    print('🤖 LLM (with RAG):');
    print('   $augmented');
    print('${'-' * 60}');
  }

  print('');
  print('== What just happened =====================================');
  print('The "no RAG" answers are what an LLM without your handbook');
  print('would say — polite refusals or, worse in production, made-up');
  print('confident answers.');
  print('');
  print('The "with RAG" answers are grounded in your data. In a real');
  print('deployment, `pretendLLM` becomes a call to a real model with');
  print('a prompt like:');
  print('');
  print('   You are a helpful assistant. Answer the user question');
  print('   using ONLY the passages below. If the passages do not');
  print('   contain the answer, say so honestly.');
  print('');
  print('   PASSAGES:');
  print('   1. <retrieved[0]>');
  print('   2. <retrieved[1]>');
  print('');
  print('   USER: <question>');
  print('');
  print('The retrieval logic — the interesting part — is done. The');
  print('LLM is now just a template renderer with reasoning ability.');
}
