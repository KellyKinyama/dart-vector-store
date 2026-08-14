# 11. Retrieval-Augmented Generation (RAG)

Runnable examples:
* [`bin/example_10_rag_basics.dart`](../bin/example_10_rag_basics.dart)
* [`bin/example_11_rag_pipeline.dart`](../bin/example_11_rag_pipeline.dart)
* [`bin/example_12_rag_chat.dart`](../bin/example_12_rag_chat.dart)

## The problem

Large language models are impressive but they:

1. **Don't know your data.** They were trained on a snapshot of the
   internet before your company existed / your document was written
   / last Tuesday.
2. **Make things up (hallucinate).** When they don't know, they
   confidently invent plausible answers.
3. **Have a token budget.** You can't paste your 500-page manual
   into every prompt.

You want the LLM to answer *from your data*, honestly, and cheaply.

## The idea: retrieve, then generate

**RAG** — Retrieval-Augmented Generation — is a two-step pattern:

```
                            ┌──────────────┐
   user question ────────►  │              │
                            │  Vector      │  top-k passages
                            │  search      │ ─────────────┐
   corpus (once, offline)   │  (this lib)  │              │
      │                     └──────────────┘              ▼
      ▼                                            ┌──────────────┐
   [chunk + embed]                                 │  LLM prompt: │
      │                                            │  "Answer     │
      ▼                                            │   using ONLY │
   [Index.add()]                                   │   these:"    │
                                                   │   passage 1  │
                                                   │   passage 2  │
                                                   │   ...        │
                                                   │  Q: <user>"  │
                                                   └──────────────┘
                                                          │
                                                          ▼
                                                    grounded answer
```

* **Retrieve**: use a vector index (Flat / IVF / HNSW / ...) to find
  the `k` passages most relevant to the user's question.
* **Augment the prompt**: paste those passages into the LLM prompt
  as *context*.
* **Generate**: let the LLM produce an answer that quotes / cites /
  reasons over the retrieved passages.

Everything you learned in chapters 1–10 is the *R* — the retrieval
half. The *G* is any LLM you like (Ollama, OpenAI, Claude, …).

## What this library gives you

* **Storage & search** — the `Index` classes.
* A tiny **`HashedBagEncoder`** to turn text into vectors offline,
  so you can run RAG examples with zero network / zero API keys.

`HashedBagEncoder` is a **lexical** encoder (feature-hashing bag of
words). It's honest: querying `"automobile"` won't find a document
that only mentions `"car"`, because the hashes don't overlap.
Swap it for a real semantic embedding model whenever you need real
semantic behaviour — the surrounding `IndexFlat`, `IndexHNSWFlat`,
`IndexIDMap`, etc. code doesn't change at all.

## The `TextEncoder` interface

```dart
abstract class TextEncoder {
  int get dim;
  Float32List encode(String text);
  Float32List encodeBatch(List<String> texts);   // n * dim, row-major
}
```

Implement this against any embedding API to plug your own model in:

```dart
class OllamaEncoder implements TextEncoder {
  @override final int dim = 768;
  @override Float32List encode(String text) { /* HTTP call */ }
}
```

The examples in this chapter never call an LLM directly — they show
how to build the retrieval half so cleanly that dropping in a real
LLM at the end is trivial.

## What each example teaches

| Example | Focus |
|---------|-------|
| [`example_10_rag_basics.dart`](../bin/example_10_rag_basics.dart) | Smallest possible RAG: encode a corpus, search, print retrieved passages. |
| [`example_11_rag_pipeline.dart`](../bin/example_11_rag_pipeline.dart) | Full pipeline — chunking, IDMap, choosing an index, doc-level aggregation. |
| [`example_12_rag_chat.dart`](../bin/example_12_rag_chat.dart) | Multi-turn "chatbot": with-RAG vs no-RAG side by side, showing where hallucinations come from. |

## Practical tips

* **Chunk deliberately.** 100–500 tokens per chunk is standard. Too
  small and you lose context; too big and the top-k answer is
  buried. Semantic paragraph breaks are usually better than fixed
  windows.
* **Normalize embeddings, use inner product.** Every serious
  embedding model outputs unit-norm vectors and expects cosine
  similarity. `l2Normalize(xs, d)` + `Metric.innerProduct` is the
  canonical setup.
* **Store chunk-level metadata in a plain Dart map** — the vector
  index only tracks `id → vector`; you keep `id → (doc, text)`
  yourself. `IndexIDMap` makes the ids yours to choose.
* **Rerank the top-k with a stronger model** if quality matters.
  A cheap Flat/HNSW retrieval + a slower cross-encoder rerank on
  the top-20 is a very common recipe.
* **Log what you retrieve.** RAG failures are almost always
  "retrieval didn't return the right passage" not "the LLM was
  dumb". Inspect the retrieved chunks first.

## Next

You've now toured every core FAISS concept from the wiki and seen
how they slot into a real application. Head back to the
[cheat sheet](10-choosing-an-index.md) for a decision tree on which
index to reach for.
