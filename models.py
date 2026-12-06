import numpy as np

class Node:
    def __init__(self, feature=None, threshold=None, 
                 left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
class DecisionTreeClassifier:
    def __init__(self, min_samples, max_depth):
        self.min_samples = min_samples
        self.max_depth = max_depth
    def entropy(y):
        classes, counts = np.unique(y, return_counts = True)
        

    def build_tree(self, dataset):
        pass