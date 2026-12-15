import numpy as np
from processor import load_data
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    silhouette_score,
)


def map_clusters_to_labels(clusters, y_true, n_clusters):
    mapping = {}
    for cluster_id in range(n_clusters):
        mask = clusters == cluster_id
        if np.any(mask):
            mapping[cluster_id] = int(np.bincount(y_true[mask]).argmax())
        else:
            mapping[cluster_id] = 0
    return mapping


def predict_mapped_labels(kmeans_model, x_data, mapping):
    clusters = kmeans_model.predict(x_data)
    return np.array([mapping[c] for c in clusters]), clusters


def tune_kmeans(x_train, y_train, x_val, y_val):
    k_values = [5, 8, 10, 15]
    best_k = None
    best_val_acc = 0.0
    best_model = None
    best_mapping = None

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        train_clusters = kmeans.fit_predict(x_train)
        mapping = map_clusters_to_labels(train_clusters, y_train, k)

        val_pred, val_clusters = predict_mapped_labels(kmeans, x_val, mapping)
        val_acc = accuracy_score(y_val, val_pred)
        val_sil = silhouette_score(x_val, val_clusters)

        print(f"k={k:<4} | Val Mapped Acc: {val_acc:.4f} | Val Silhouette: {val_sil:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_k = k
            best_model = kmeans
            best_mapping = mapping

    print("-" * 50)
    print(f"Best K: {best_k} | Best Validation Mapped Accuracy: {best_val_acc:.4f}")
    return best_model, best_k, best_mapping


if __name__ == "__main__":
    x_train, x_val, x_test, y_train, y_val, y_test, le, _ = load_data()
    best_kmeans, best_k, best_mapping = tune_kmeans(x_train, y_train, x_val, y_val)

    print("\nCluster to Most Frequent True Label Mapping:")
    for cluster_id, label_idx in best_mapping.items():
        print(f"  Cluster {cluster_id} -> {le.classes_[label_idx]}")

    test_pred, test_clusters = predict_mapped_labels(best_kmeans, x_test, best_mapping)
    test_sil = silhouette_score(x_test, test_clusters)

    print(f"\nK-Means Test Silhouette Score: {test_sil:.4f}")
    print(f"K-Means Test Mapped Accuracy: {accuracy_score(y_test, test_pred):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
    print(
        "Classification Report:\n",
        classification_report(y_test, test_pred, target_names=le.classes_, zero_division=0),
    )