import 'dart:math' as math;
import 'dart:typed_data';

/// Contract for anything that turns strings into dense unit-norm
/// vectors — the "E" in the RAG pipeline.
///
/// Real projects use a neural embedding model (sentence-transformers,
/// CLIP, OpenAI, Ollama, ...). For offline demos we ship a
/// deterministic [HashedBagEncoder]. Both types implement the same
/// interface so the surrounding retrieval code doesn't change when you
/// swap encoders.
abstract class TextEncoder {
  int get dim;

  /// Encode one string to a `Float32List` of length [dim].
  Float32List encode(String text);

  /// Encode `n` strings to a single row-major `Float32List` of length
  /// `n * dim`, ready to be passed straight into `Index.add`.
  Float32List encodeBatch(List<String> texts) {
    final out = Float32List(texts.length * dim);
    for (var i = 0; i < texts.length; i++) {
      out.setRange(i * dim, (i + 1) * dim, encode(texts[i]));
    }
    return out;
  }
}

/// Hashed bag-of-words encoder — the "feature hashing" trick, a
/// classic lightweight baseline for text vectorization.
///
/// For each token:
///  * hash the token to a bucket in `[0, dim)`
///  * add ±1 to that bucket (sign hashed separately to avoid bias)
///
/// Optional `ngram > 1` concatenates consecutive tokens for a mild
/// phrase signal. Optional `charNgramMin`/`charNgramMax > 0` also
/// hashes character sub-sequences of each token (the fastText trick)
/// so morphological variants — `plane` / `planes` / `airplane` —
/// share overlapping buckets. The output is L2-normalized so that
/// dot product equals cosine similarity — pair with
/// [Metric.innerProduct].
///
/// **This is still a lexical encoder**, not a semantic one. Queries
/// like "PTO" won't match documents that only say "paid time off",
/// because the tokens share no characters. For real semantic
/// retrieval, implement [TextEncoder] with a call to your favourite
/// embedding model.
class HashedBagEncoder extends TextEncoder {
  HashedBagEncoder({
    this.dim = 256,
    this.ngram = 1,
    this.charNgramMin = 3,
    this.charNgramMax = 5,
    this.lowercase = true,
  }) {
    if (dim <= 0) throw ArgumentError.value(dim, 'dim', 'must be > 0');
    if (ngram < 1) throw ArgumentError.value(ngram, 'ngram', 'must be >= 1');
    if (charNgramMin < 0 || charNgramMax < charNgramMin) {
      throw ArgumentError(
        'invalid char ngram range: [$charNgramMin, $charNgramMax]',
      );
    }
  }

  @override
  final int dim;
  final int ngram;
  final int charNgramMin;
  final int charNgramMax;
  final bool lowercase;

  static final RegExp _tokenRe = RegExp(r"[A-Za-z0-9']+");

  List<String> _wordTokens(String text) {
    final matches = _tokenRe.allMatches(lowercase ? text.toLowerCase() : text);
    final tokens = <String>[];
    for (final m in matches) {
      final t = m.group(0)!;
      if (t.length >= 2) tokens.add(t);
    }
    if (ngram == 1) return tokens;
    final out = <String>[...tokens];
    for (var n = 2; n <= ngram; n++) {
      for (var i = 0; i + n <= tokens.length; i++) {
        out.add(tokens.sublist(i, i + n).join(' '));
      }
    }
    return out;
  }

  int _bucket(String token) => (token.hashCode & 0x7fffffff) % dim;

  double _sign(String token) =>
      ((token + '#sgn').hashCode & 1) == 0 ? 1.0 : -1.0;

  @override
  Float32List encode(String text) {
    final vec = Float32List(dim);
    for (final t in _wordTokens(text)) {
      vec[_bucket(t)] += _sign(t);
      if (charNgramMax > 0) {
        // fastText-style char ngrams anchored inside a single token.
        // Length-limited: covers `charNgramMin..min(charNgramMax, len)`.
        final wrapped = '<$t>';
        for (var n = charNgramMin; n <= charNgramMax; n++) {
          if (n > wrapped.length) break;
          for (var i = 0; i + n <= wrapped.length; i++) {
            final ng = wrapped.substring(i, i + n);
            vec[_bucket(ng)] += _sign(ng);
          }
        }
      }
    }
    var norm = 0.0;
    for (var i = 0; i < dim; i++) {
      norm += vec[i] * vec[i];
    }
    if (norm > 0) {
      final inv = 1.0 / math.sqrt(norm);
      for (var i = 0; i < dim; i++) {
        vec[i] *= inv;
      }
    }
    return vec;
  }
}
