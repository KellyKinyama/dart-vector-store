/// Computes the Jaccard similarity between two sets.
/// The Jaccard similarity is defined as the size of the intersection divided by the size of the union of the two sets.
/// Returns a value between 0 and 1, where 0 indicates no similarity and 1 indicates identical sets.
/// If both sets are empty, the function returns 1.0.
/// Example:
/// ```dart
/// final setA = {1, 2, 3};
/// final setB = {2, 3, 4};
/// print(jaccard(setA, setB)); // Output: 0.5
/// ```

double jaccard(Set a, Set b) {
  final intersection = a.intersection(b).length;
  final union = a.union(b).length;
  return union == 0 ? 1.0 : intersection / union;
}

void main(List<String> args) {
  final setA = {1, 2, 3};
  final setB = {2, 3, 4};
  print(jaccard(setA, setB)); // Output: 0.5
}
