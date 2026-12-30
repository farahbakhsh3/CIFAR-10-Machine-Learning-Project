# Changelog

## Unreleased

### Fixed
- Keep all ten CIFAR-10 classes in confusion matrices and classification reports, even when an evaluation split contains no samples for a class.
- Avoid division-by-zero when calculating per-class accuracy for absent classes.
- Set scikit-learn's `zero_division` behavior explicitly to `0` for stable precision, recall, and F1 reporting.
