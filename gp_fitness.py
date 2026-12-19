import numpy as np
from sklearn import preprocessing
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


def make_classifier(classifier_idx, random_state):
    if classifier_idx == 1:
        return LinearSVC(random_state=random_state)
    if classifier_idx == 2:
        return RandomForestClassifier(random_state=random_state)
    if classifier_idx == 3:
        return LogisticRegression(random_state=random_state, max_iter=1000)
    return ExtraTreesClassifier(random_state=random_state)


def confusion_from_scores(scores):
    """Measure ambiguity from the gap between the two highest class scores."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))
    row_min = np.min(scores, axis=1, keepdims=True)
    row_range = np.max(scores, axis=1, keepdims=True) - row_min
    normalised = np.divide(
        scores - row_min,
        row_range,
        out=np.zeros_like(scores),
        where=row_range > 0,
    )
    top_two = np.partition(normalised, -2, axis=1)[:, -2:]
    margin = np.max(top_two, axis=1) - np.min(top_two, axis=1)
    return 1.0 - margin


def normalise_ensemble_scores(scores):
    """Convert probability or decision scores to equal-weight class scores."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))
    scores = scores - np.min(scores, axis=1, keepdims=True)
    row_range = np.max(scores, axis=1, keepdims=True)
    scores = np.divide(
        scores,
        row_range,
        out=np.zeros_like(scores),
        where=row_range > 0,
    )
    row_sum = np.sum(scores, axis=1, keepdims=True)
    class_count = scores.shape[1]
    return np.divide(
        scores,
        row_sum,
        out=np.full_like(scores, 1.0 / class_count),
        where=row_sum > 0,
    )


def fit_ensemble_member_scores(
    train_features,
    train_labels,
    test_features,
    classifier_idx,
    random_state,
):
    scaler = preprocessing.MinMaxScaler()
    train_norm = scaler.fit_transform(train_features)
    test_norm = scaler.transform(test_features)
    classifier = make_classifier(classifier_idx, random_state)
    classifier.fit(train_norm, train_labels)
    if hasattr(classifier, "predict_proba"):
        raw_scores = classifier.predict_proba(test_norm)
    else:
        raw_scores = classifier.decision_function(test_norm)
    return normalise_ensemble_scores(raw_scores), classifier.classes_


def adaptive_class_weights(class_recalls, class_count):
    """Calculate generation-level class weights from valid GP recalls."""
    class_recalls = np.asarray(class_recalls, dtype=float)
    if class_recalls.size == 0:
        return np.full(class_count, 1.0 / class_count)
    if class_recalls.ndim != 2 or class_recalls.shape[1] != class_count:
        raise ValueError("Class recall matrix has an unexpected shape")

    mean_error = np.mean(1.0 - class_recalls, axis=0)
    error_sum = float(np.sum(mean_error))
    if not np.isfinite(error_sum) or error_sum <= 0.0:
        return np.full(class_count, 1.0 / class_count)
    return mean_error / error_sum


def evaluate_features_holdout(train_features, train_labels, validation_features,
                              validation_labels, classifier_idx, seed):
    """Fit on the full candidate subset; score an independent, fixed holdout."""
    train_labels = np.asarray(train_labels)
    validation_labels = np.asarray(validation_labels)
    classes = np.unique(train_labels)
    if not np.array_equal(classes, np.unique(validation_labels)):
        raise ValueError("Training and validation must contain the same classes")
    scaler = preprocessing.MinMaxScaler()
    train_norm = scaler.fit_transform(train_features)
    validation_norm = scaler.transform(validation_features)
    classifier = make_classifier(classifier_idx, seed)
    classifier.fit(train_norm, train_labels)
    predictions = classifier.predict(validation_norm)
    seen = np.asarray([np.sum(validation_labels == c) for c in classes], dtype=np.int64)
    errors = np.asarray([np.sum((validation_labels == c) & (predictions != c))
                         for c in classes], dtype=np.int64)
    return 1.0 - errors / seen, errors, seen


def adaptive_weighted_fitness(class_recalls, class_weights):
    class_recalls = np.asarray(class_recalls, dtype=float)
    class_weights = np.asarray(class_weights, dtype=float)
    if class_recalls.shape != class_weights.shape:
        raise ValueError("Class recalls and weights must have the same shape")
    return float(np.dot(class_weights, class_recalls))


def evaluate_features_5fold(features, labels, classifier_idx, cv_seed):
    """Return per-class recall and one out-of-fold result per sample."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    oof_predictions = np.empty_like(labels)
    oof_confusion = np.empty(len(labels), dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed)

    for fold, (fit_indices, validation_indices) in enumerate(
        splitter.split(features, labels)
    ):
        scaler = preprocessing.MinMaxScaler()
        fold_train = scaler.fit_transform(features[fit_indices])
        fold_validation = scaler.transform(features[validation_indices])
        classifier = make_classifier(classifier_idx, cv_seed + fold)
        classifier.fit(fold_train, labels[fit_indices])
        oof_predictions[validation_indices] = classifier.predict(fold_validation)
        if hasattr(classifier, "predict_proba"):
            scores = classifier.predict_proba(fold_validation)
        else:
            scores = classifier.decision_function(fold_validation)
        oof_confusion[validation_indices] = confusion_from_scores(scores)

    per_class_recall = np.asarray([
        np.mean(oof_predictions[labels == class_label] == class_label)
        for class_label in np.unique(labels)
    ], dtype=float)
    return per_class_recall, oof_predictions, oof_confusion
