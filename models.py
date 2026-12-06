import numpy as np
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, 
                 left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTreeClassifier:
    def __init__(self, min_samples = 2, max_depth = 2):
        self.min_samples = min_samples
        self.max_depth = max_depth
    def entropy(self, y):
        classes, counts = np.unique(y, return_counts = True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs))
    def information_gain(self, parent, left, right):
        n = len(parent)
        n_left = len(left)
        n_right = len(right)
        children = (n_left/n) * self.entropy(left) + (n_right/n) * self.entropy(right)
        return self.entropy(parent) - children
    def split(self, dataset, feature_idx, threshold):
        mask = dataset[:, feature_idx] <= threshold
        return dataset[mask], dataset[~mask]
    def best_split(self, dataset, n_features):
        best_split = {"feature_idx": None, "threshold": None, "info_gain": -1,
        "left_dataset": None, "right_dataset": None}
        for feature_idx in range(n_features):
            features = dataset[:, feature_idx]
            thresholds = np.unique(features)
            for threshold in thresholds:
                left_dataset, right_dataset = self.split(dataset, feature_idx, threshold)
                if len(left_dataset) > 0 and len(right_dataset) > 0:
                    parent_y, left_y, right_y = dataset[:, -1], left_dataset[:, -1], right_dataset[:, -1]
                    info_gain = self.information_gain(parent_y, left_y, right_y)
                    if info_gain > best_split["info_gain"]:
                        best_split["feature_idx"] = feature_idx
                        best_split["threshold"] = threshold
                        best_split["info_gain"] = info_gain
                        best_split["left_dataset"] = left_dataset
                        best_split["right_dataset"] = right_dataset
        return best_split
    def build_tree(self, dataset, curr_depth = 0):
        X, y = dataset[:, :-1], dataset[:, -1]
        n_samples, n_features = X.shape
        if n_samples >= self.min_samples and curr_depth < self.max_depth:
            best_split = self.best_split(dataset, n_features)
            if best_split["info_gain"] > 0:
                left_child = self.build_tree(best_split["left_dataset"], curr_depth + 1)
                right_child = self.build_tree(best_split["right_dataset"], curr_depth + 1)
                return Node(best_split["feature_idx"], best_split["threshold"],
                left_child, right_child)
        leaf_val = Counter(y).most_common(1)[0][0]
        return Node(value = leaf_val)
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1, 1)
        dataset = np.concatenate([X, y.reshape(-1, 1)], axis = 1)
        self.root = self.build_tree(dataset)
    def predict_class(self, row, node):
        if node.value is not None:
            return node.value
        feature_val = row[node.feature]
        if feature_val <= node.threshold:
            return self.predict_class(row, node.left)
        return self.predict_class(row, node.right)
    def predict(self, X):
        predictions = [self.predict_class(row, self.root) for row in X]
        return np.array(predictions)

class KNN:
    def __init__(self, k):
        self.k = k
    def distance(self, a, b):
        return np.sqrt(np.sum((b-a)**2))
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype = float)
        self.y_train = np.asarray(y)
    def predict_class(self, new_point):
        distances = [self.distance(point, new_point) for point in self.X_train]
        k_nearest_idx = np.argsort(distances)[:self.k]
        k_nearest_label = [self.y_train[i] for i in k_nearest_idx]
        return Counter(k_nearest_label).most_common(1)[0][0]
    def predict(self, new_points):
        predictions = [self.predict_class(new_point) for new_point in new_points]
        return np.array(predictions)