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
    def entropy(y):
        classes, counts = np.unique(y, return_counts = True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs))
    def information_gain(self, parent, left, right):
        n = len(parent)
        n_left = len(left)
        n_right = len(right)
        children = (n_left/n) * self.entropy(self.left) + (n_right/n) * self.entropy(self.right)
        return self.entropy(self.parent) - children
    def split(self, dataset, feature_idx, threshold):
        left_dataset = np.array([row for row in dataset if row[feature_idx] <= threshold])
        right_dataset = np.array([row for row in dataset if row[feature_idx] > threshold])
        return left_dataset, right_dataset
    def best_split(self, dataset, n_features):
        best_split = {"feature_idx": None, "threshold": None, "info_gain": -1,
        "left_dataset": None, "right_dataset": None}
        for feature_idx in range(n_features):
            features = dataset[:, feature_idx]
            thresholds = np.unique(features)
            for threshold in thresholds:
                left_dataset, right_dataset = self.split(features, feature_idx, threshold)
                if left_dataset and right_dataset:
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
        if n_samples >= self.min_samples and curr_depth <= self.max_depth:
            best_split = self.best_split(dataset, n_features)
            if best_split["info_gain"] > 0:
                left_child = self.build_tree(best_split["left_dataset"], curr_depth + 1)
                right_child = self.build_tree(best_split["right_dataset"], curr_depth + 1)
                return Node(best_split["feature_idx"], best_split["threshold"], best_split["info_gain"],
                best_split["left_dataset"], best_split["right_dataset"])
        leaf_val = Counter(y).most_common(1)[0][0]
        return Node(value = leaf_val)
    def fit(self, X, y):
        dataset = np.concatenate([X, y.reshape(-1, 1)], axis = 1)
        self.root = self.build_tree(dataset)
    def predict_class(self, row, node):
        if node.value != None:
            return node.value
        feature_val = row[node.feature_idx]
        if feature_val <= node.threshold:
            return self.predict_class(row, node.left)
        else:
            return self.predict_class(row, node.right)
    def predict(self, X):
        predictions = [self.predict_class(row, self.root) for row in X]
        return predictions
        