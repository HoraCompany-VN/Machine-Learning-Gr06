import numpy as np

# QUY ƯỚC CHUNG (cả nhóm phải theo)
#   dataset : np.ndarray (n_samples, n_features + 1), CỘT CUỐI là nhãn
#   X       : np.ndarray (n_samples, n_features), toàn giá trị số
#   y       : np.ndarray (n_samples,)
#   Cây nhị phân: x[feature_idx] <= threshold -> trái, ngược lại -> phải


class Node:  # [Người 1]
    def __init__(self, feature_idx=None, threshold=None, left=None,
                 right=None, info_gain=None, value=None, majority=None):
        # Decision Node
        self.feature_idx = feature_idx  # int
        self.threshold = threshold      # float
        self.left = left                # Node
        self.right = right              # Node
        self.info_gain = info_gain      # float
        self.majority = majority        # nhãn đa số tại node (dùng để prune)
        
        # Leaf Node
        self.value = value              # nhãn dự đoán, None nếu không phải lá

    def is_leaf_node(self):
        return self.value

def entropy(y : np.ndarray):  # [Người 2] mục 3.3
    """Ra: float >= 0. Một lớp duy nhất -> 0; hai lớp 50/50 -> 1."""
    # Đo lường độ hỗn tạp (impurity) howajc độ không chắc chắn của tập dữ liệu S với nhãn mục tiêu y
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def gini(y):  # [Người 2] mục 3.4
    """Ra: float >= 0. Một lớp duy nhất -> 0; hai lớp 50/50 -> 0.5."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size
    return float(1.0 - np.sum(probs ** 2))


def information_gain(y, y_left, y_right):  # [Người 3] mục 3.2-3.4
    # Đo lường thông tin thu được (Entropy ban đầu - Tổng entropy của các tập con sau khi chia theo thuộc tính)
    parent_entropy = entropy(y)

    if len(y_left)==0 or len(y_right)==0:
        return 0
    n = len(y)
    n_l, n_r = len(y_left), len(y_right)
    e_l, e_r = entropy(y[y_left]), entropy(y[y_right])
    child_entropy = (n_l/n) * e_l + (n_r/n) * e_r
    info_gain = parent_entropy - child_entropy
    return info_gain


def gain_ratio(y, y_left, y_right):  # [Người 3] mục 3.8
    """Ra: float = information_gain / entropy của phép chia
    (tính theo tỉ lệ số mẫu trái/phải). Mẫu số = 0 -> trả 0.0."""
    info_gain = information_gain(y, y_left, y_right)
    E = entropy(y)
    return info_gain / E


class DecisionTree:
    def __init__(self, min_samples_split=2, max_depth=None, n_features=None,criterion="entropy"):  # [Người 1]
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth      # None = không giới hạn
        self.criterion = criterion
        self.n_features = n_features
        self.root = None # Lưu trữ node gốc

    def leaf_value(self, y):  # [Người 1] Hình 9.2
        """Ra: nhãn xuất hiện nhiều nhất trong y."""
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def should_stop(self, y, curr_depth):  # [Người 1] mục 5
        """Ra: True nếu y chỉ có 1 lớp, HOẶC đạt max_depth,
        HOẶC len(y) < min_samples_split. Ngược lại False."""
        n_labels = len(np.unique(y))
        reached_max_depth = (self.max_depth is not None) and (curr_depth >= self.max_depth)
        return bool(n_labels <= 1 or reached_max_depth or len(y) < self.min_samples_split)

    def split(self, dataset, feature_idx, threshold):  # [Người 4]
        """Ra: (left, right), là 2 mảng cùng số cột với dataset.
        left: các dòng <= threshold; right: các dòng > threshold."""
        dataset = np.asarray(dataset)
        if dataset.ndim != 2:
            raise ValueError("dataset phải là mảng 2 chiều (n_samples, n_features + 1).")

        n_features = dataset.shape[1] - 1
        if not (0 <= feature_idx < n_features):
            raise IndexError(f"feature_idx={feature_idx} nằm ngoài phạm vi [0, {n_features - 1}].")

        mask = dataset[:, feature_idx] <= threshold
        left = dataset[mask]
        right = dataset[~mask]
        return left, right

    def best_split(self, dataset, n_features):  # [Người 5] mục 3.10
        """Thử mọi feature và mọi threshold, bỏ cách chia có một bên rỗng.
        Ra: dict {"feature_idx", "threshold", "left", "right", "info_gain"}
        của cách chia tốt nhất; None nếu không chia được."""
        dataset = np.asarray(dataset)
        y = dataset[:, -1]
        best = None
        best_gain = -np.inf

        for feature_idx in range(n_features):
            # Các giá trị khác nhau của feature, đã sắp xếp tăng dần
            thresholds = np.unique(dataset[:, feature_idx])

            for threshold in thresholds:
                left, right = self.split(dataset, feature_idx, threshold)

                # Bỏ cách chia có một bên rỗng
                if len(left) == 0 or len(right) == 0:
                    continue

                gain = information_gain(y, left[:, -1], right[:, -1], self.criterion)

                # Bằng nhau thì giữ cách chia tìm thấy trước
                if gain > best_gain:
                    best_gain = gain
                    best = {
                        "feature_idx": feature_idx,
                        "threshold": float(threshold),
                        "left": left,
                        "right": right,
                        "info_gain": float(gain),
                    }

        return best

    def build_tree(self, dataset, curr_depth=0):  # [Người 6] Hình 9.2
        # Tách tập dữ liệu thành X và y
        X = dataset[:, :-1]
        y = dataset[:, -1]

        # Tìm nhãn xuất hiện nhiều nhất tại node hiện tại
        majority = self.leaf_value(y)

        # Kiểm tra điều kiện dừng
        if self.should_stop(y, curr_depth):
            return Node(value=majority, majority=majority)
        # Tìm cách chia dữ liệu tốt nhất
        best = self.best_split(dataset, X.shape[1])
        # Nếu không tìm được cách chia hoặc information gain <= 0
        if best is None or best["info_gain"] <= 0:
             return Node(value=majority, majority=majority)

         # Tạo node quyết định
        node = Node(
                feature_idx=best["feature_idx"],
                threshold=best["threshold"],
                info_gain=best["info_gain"],
                majority=majority
            )

         # Đệ quy xây dựng cây con bên trái
        node.left = self.build_tree(best["left"], curr_depth + 1)

        # Đệ quy xây dựng cây con bên phải
        node.right = self.build_tree(best["right"], curr_depth + 1)

        return node
    def fit(self, X, y):  # [Người 6]
        """Ghép X, y thành dataset rồi gọi build_tree.
        Gán self.root. Ra: self."""
       
        # Chuyển X và y thành mảng NumPy
        X = np.asarray(X)
        y = np.asarray(y).flatten()

        # Tạo dataset, cột cuối cùng là nhãn
        dataset = np.empty((X.shape[0], X.shape[1] + 1), dtype=object)
        dataset[:, :-1] = X
        dataset[:, -1] = y

        # Xây dựng cây quyết định từ node gốc
        self.root = self.build_tree(dataset)

        return self


    def predict(self, X):  # [Người 7]
        """Gọi predict_class cho từng dòng. Ra: np.ndarray (n_samples,)."""
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.root is None:
            raise ValueError("Cây chưa được huấn luyện. Hãy gọi fit() trước khi dự đoán.")
        return np.array([self.predict_class(row, self.root) for row in X])

    def predict_class(self, row, node):  # [Người 7]
        """Đi từ node xuống lá. Ra: nhãn (value của lá)."""
        if node is None:
            raise ValueError("Node không được là None.")
        # Nếu là nút lá (có nhãn dự đoán value)
        if node.value is not None:
            return node.value

        # Nếu là nút trong: so sánh giá trị thuộc tính với threshold
        # Quy ước: <= threshold -> rẽ trái, ngược lại -> rẽ phải
        if row[node.feature_idx] <= node.threshold:
            return self.predict_class(row, node.left)
        return self.predict_class(row, node.right)

    def accuracy(self, X, y):  # [Người 7]
        """Ra: float trong [0, 1] = tỉ lệ dự đoán đúng."""
        y = np.asarray(y)
        if y.size == 0:
            return 0.0
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))

    def print_tree(self, node=None, depth=0, indent="|   "):  # [Người 8]
        """node=None -> bắt đầu từ self.root. Ra: None, chỉ in, ví dụ:
        X0 <= 30.0 ? (gain=0.420)
        |   X1 <= 0.5 ?
        |   |   Leaf: 1
        """
        pass

    def prune(self, node, val_dataset):  # [Người 8] mục 6.3 Reduced Error Pruning
        """Duyệt từ dưới lên. Thay node bằng lá (value=majority) nếu accuracy
        trên val_dataset không giảm. Ra: Node sau khi cắt."""
        pass
