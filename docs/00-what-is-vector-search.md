# 0. What is vector search?

## The problem

You have a big pile of *things* — documents, images, songs, product
descriptions, faces, sound clips — and you want to answer questions
like:

* "Find the 10 most similar images to this one."
* "Suggest documents relevant to this search query."
* "Group these users by taste."
* "Detect near-duplicates in this dataset."

Traditional databases can't answer these. `SELECT * WHERE title =
'cat'` only finds the exact string `cat`. It won't return *"kitten"*,
*"tabby"*, or a photo of a Persian.

## The idea: everything becomes a vector

Modern machine-learning models turn every "thing" into a fixed-length
list of numbers — a **vector** in some d-dimensional space:

```
"cat"           →  [0.12, -0.44, 0.91, ..., 0.03]   (say 384 numbers)
"kitten"        →  [0.14, -0.42, 0.88, ..., 0.05]
"stock market"  →  [-0.71, 0.30, 0.02, ..., -0.66]
```

These vectors — called **embeddings** — have a magical property: two
things that are *semantically similar* end up close together in
d-dimensional space, and things that are unrelated end up far apart.

So "find similar things" becomes a purely geometric question:

> Given a query vector `q`, find the `k` database vectors closest to `q`
> under some distance metric.

That's it. That's the whole game. This is called **nearest-neighbour
search** (a.k.a. vector search, similarity search).

## Why is it hard?

Because embeddings are big and there are lots of them.

* A typical embedding is 128 – 1536 dimensions.
* A production dataset might have 1 million – 1 billion vectors.
* Users want an answer in **milliseconds**.

The naive solution — compare `q` to every database vector, keep the
top-k — is called **exact / brute-force search**. It's simple and
100% accurate, but for `n = 1 000 000 000` vectors and `d = 512` it
costs `n * d = 512 billion` floating-point multiplies **per query**.
Nobody has time for that.

Real systems trade a tiny bit of accuracy for enormous gains in speed
and memory. That trade-off, done well, is what FAISS (and this
library) is all about.

## The three axes you'll always be trading

Every index in this library, and every index in FAISS, is a knob on
these three dials:

```
     Accuracy (recall)
            ▲
            │
            │
            │
            └──────►  Speed / Query latency
           ╱
          ╱
         ▼
      Memory footprint
```

* **Accuracy**: how often the returned top-k matches the "true" top-k
  from brute-force search. Measured as **recall@k**.
* **Speed**: how long a query takes.
* **Memory**: bytes stored per vector.

You'll see this triangle in every subsequent chapter. The whole point
of picking a specific index type is deciding where on the triangle you
want to sit.

## Next

Head to [chapter 1](01-flat-and-metrics.md) and see the simplest
possible index — `IndexFlat` — running with real numbers.
