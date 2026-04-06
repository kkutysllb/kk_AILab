"""
ML 算法执行服务
支持常用 ML 算法的运行，返回指标和可视化数据
"""

import numpy as np
from typing import Any, Optional


# ── 数据预处理 ────────────────────────────────────────────────────────────────

def preprocess_data(X: np.ndarray, y: np.ndarray, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    数据预处理管道
    config 支持的键：
    - scaler: 'standard' | 'minmax' | None
    - handle_missing: 'mean' | 'median' | 'drop' | None
    - handle_outliers: 'iqr' | 'zscore' | None
    - outlier_threshold: float (IQR 倍数或 Z-score 阈值)
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.impute import SimpleImputer

    # 1. 缺失值处理
    missing_strategy = config.get('handle_missing')
    if missing_strategy and missing_strategy != 'none':
        if missing_strategy == 'drop':
            # 删除含缺失值的行
            mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
            X, y = X[mask], y[mask]
        else:
            # 填充缺失值
            imputer = SimpleImputer(strategy=missing_strategy)
            X = imputer.fit_transform(X)
            if np.isnan(y).any():
                y_imputer = SimpleImputer(strategy=missing_strategy)
                y = y_imputer.fit_transform(y.reshape(-1, 1)).ravel()

    # 2. 异常值处理
    outlier_method = config.get('handle_outliers')
    if outlier_method and outlier_method != 'none':
        threshold = config.get('outlier_threshold', 1.5 if outlier_method == 'iqr' else 3.0)

        if outlier_method == 'iqr':
            # IQR 方法
            Q1 = np.percentile(X, 25, axis=0)
            Q3 = np.percentile(X, 75, axis=0)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            mask = np.all((X >= lower) & (X <= upper), axis=1)
            X, y = X[mask], y[mask]

        elif outlier_method == 'zscore':
            # Z-score 方法
            z_scores = np.abs((X - X.mean(axis=0)) / X.std(axis=0))
            mask = np.all(z_scores < threshold, axis=1)
            X, y = X[mask], y[mask]

    # 3. 特征缩放
    scaler_type = config.get('scaler')
    if scaler_type == 'standard':
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)

    return X, y


# ── 数据集生成 ────────────────────────────────────────────────────────────────

def _make_regression_dataset(n_samples: int = 200, noise: float = 20.0, random_state: int = 42):
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=n_samples, n_features=1, noise=noise, random_state=random_state)
    return X, y

def _make_classification_dataset(n_samples: int = 200, n_features: int = 2,
                                   n_classes: int = 2, random_state: int = 42):
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_features, n_redundant=0,
        n_classes=n_classes, random_state=random_state
    )
    return X, y

def _make_blobs_dataset(n_samples: int = 200, n_clusters: int = 3, random_state: int = 42):
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=n_samples, centers=n_clusters,
                      n_features=2, random_state=random_state)
    return X, y


# ── 各算法执行函数 ─────────────────────────────────────────────────────────────

def run_linear_regression(config: dict) -> dict:
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    noise = config.get("noise", 20.0)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 200)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
    else:
        X, y = _make_regression_dataset(n_samples, noise, random_state)

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # 散点图数据（测试集，只取第一个特征维度）
    x_flat = X_test[:, 0].flatten().tolist() if X_test.ndim > 1 else X_test.flatten().tolist()
    scatter_data = [[round(float(x), 4), round(float(y), 4)]
                    for x, y in zip(x_flat, y_test.tolist())]

    # 拟合线（使用第一个特征维度）
    X_flat = X[:, 0] if X.ndim > 1 else X
    x_min, x_max = float(X_flat.min()), float(X_flat.max())
    if dataset_path:
        y_line_min = float(model.predict([[x_min] + [0] * (X.shape[1] - 1)])[0])
        y_line_max = float(model.predict([[x_max] + [0] * (X.shape[1] - 1)])[0])
    else:
        y_line_min = float(model.predict([[x_min]])[0])
        y_line_max = float(model.predict([[x_max]])[0])

    # 残差分布
    residuals = (y_test - y_pred).tolist()

    # 训练集预测（用于对比分析）
    y_pred_train_full = model.predict(X_train)
    residuals_train = (y_train - y_pred_train_full).tolist()

    # 计算训练集指标
    train_r2 = r2_score(y_train, y_pred_train_full)
    train_mse = mean_squared_error(y_train, y_pred_train_full)
    train_mae = mean_absolute_error(y_train, y_pred_train_full)

    return {
        "metrics": {
            "R²": round(r2, 4),
            "MSE": round(mse, 4),
            "MAE": round(mae, 4),
            "RMSE": round(float(np.sqrt(mse)), 4),
            "训练集R²": round(train_r2, 4),
            "训练集MSE": round(train_mse, 4),
        },
        "visualization": {
            "type": "regression",
            "scatter": scatter_data,
            "fit_line": [[round(x_min, 4), round(y_line_min, 4)],
                         [round(x_max, 4), round(y_line_max, 4)]],
            "residuals": [round(r, 4) for r in residuals],
        },
        "analysis_data": {
            "train_metrics": {
                "r2": round(train_r2, 4),
                "mse": round(train_mse, 4),
                "mae": round(train_mae, 4),
                "rmse": round(float(np.sqrt(train_mse)), 4),
            },
            "test_metrics": {
                "r2": round(r2, 4),
                "mse": round(mse, 4),
                "mae": round(mae, 4),
                "rmse": round(float(np.sqrt(mse)), 4),
            },
            "residuals": {
                "train": [round(r, 4) for r in residuals_train[:50]],  # 限制数量
                "test": [round(r, 4) for r in residuals[:50]],
            },
            "predictions": {
                "train": {
                    "y_true": [round(float(y), 4) for y in y_train[:50]],
                    "y_pred": [round(float(y), 4) for y in y_pred_train_full[:50]],
                },
                "test": {
                    "y_true": [round(float(y), 4) for y in y_test],
                    "y_pred": [round(float(y), 4) for y in y_pred],
                },
            },
        },
        "model_info": {
            "coef": round(float(model.coef_[0]), 4) if X.shape[1] == 1 else [round(float(c), 4) for c in model.coef_],
            "intercept": round(float(model.intercept_), 4),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        },
    }


def run_logistic_regression(config: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 200)
    C = config.get("C", 1.0)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = _make_classification_dataset(n_samples, 2, 2, random_state)

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(C=C, random_state=random_state, max_iter=500)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "精确率": round(precision_score(y_test, y_pred, average="weighted"), 4),
            "召回率": round(recall_score(y_test, y_pred, average="weighted"), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
        },
        "visualization": {
            "type": "confusion_matrix",
            "matrix": cm,
            "labels": [f"类别{i}" for i in range(len(cm))],
        },
        "model_info": {
            "C": C,
            "classes": len(model.classes_),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        },
    }


def run_decision_tree(config: dict) -> dict:
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.datasets import make_classification

    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 200)
    max_depth = config.get("max_depth", 5) or None
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
        feature_names = df.columns[:-1].tolist()
    else:
        X, y = make_classification(n_samples=n_samples, n_features=6, n_informative=4,
                                    n_redundant=1, random_state=random_state)
        feature_names = [f"特征{i+1}" for i in range(X.shape[1])]

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importances = model.feature_importances_.tolist()

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "树深度": int(model.get_depth()),
            "叶节点数": int(model.get_n_leaves()),
        },
        "visualization": {
            "type": "feature_importance",
            "features": feature_names,
            "importances": [round(v, 4) for v in importances],
        },
        "model_info": {
            "max_depth": max_depth,
            "actual_depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        },
    }


def run_random_forest(config: dict) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.datasets import make_classification

    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 300)
    n_estimators = config.get("n_estimators", 100)
    max_depth = config.get("max_depth", None) or None
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
        feature_names = df.columns[:-1].tolist()
    else:
        X, y = make_classification(n_samples=n_samples, n_features=8, n_informative=5,
                                    n_redundant=1, random_state=random_state)
        feature_names = [f"特征{i+1}" for i in range(X.shape[1])]

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                    random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    importances = model.feature_importances_.tolist()

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
        },
        "visualization": {
            "type": "feature_importance",
            "features": feature_names,
            "importances": [round(v, 4) for v in importances],
        },
        "model_info": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        },
    }


def run_kmeans(config: dict) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n_clusters = config.get("n_clusters", 3)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 200)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.values[:, :2]  # 取前两列用于2D可视化
        n_samples = len(X)
        y = np.zeros(len(X))  # kmeans 无监督，创建虚拟 y
    else:
        X, _ = _make_blobs_dataset(n_samples, n_clusters, random_state)
        y = np.zeros(len(X))

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)

    sil = silhouette_score(X, labels) if len(set(labels)) > 1 else 0.0

    # 散点数据，按簇分组
    clusters: list[list] = [[] for _ in range(n_clusters)]
    for i, (point, label) in enumerate(zip(X.tolist(), labels.tolist())):
        clusters[label].append([round(point[0], 4), round(point[1], 4)])

    centers = [[round(float(c[0]), 4), round(float(c[1]), 4)]
               for c in model.cluster_centers_]

    return {
        "metrics": {
            "轮廓系数": round(float(sil), 4),
            "簇内误差平方和": round(float(model.inertia_), 4),
            "迭代次数": int(model.n_iter_),
        },
        "visualization": {
            "type": "clusters",
            "clusters": clusters,
            "centers": centers,
            "n_clusters": n_clusters,
        },
        "model_info": {
            "n_clusters": n_clusters,
            "n_samples": n_samples,
        },
    }


def run_svm(config: dict) -> dict:
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 200)
    C = config.get("C", 1.0)
    kernel = config.get("kernel", "rbf")
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = _make_classification_dataset(n_samples, 2, 2, random_state)

    # 数据预处理
    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = SVC(C=C, kernel=kernel, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "支持向量数": int(sum(model.n_support_)),
        },
        "visualization": {
            "type": "confusion_matrix",
            "matrix": cm,
            "labels": [f"类别{i}" for i in range(len(cm))],
        },
        "model_info": {
            "C": C,
            "kernel": kernel,
            "n_support_vectors": int(sum(model.n_support_)),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        },
    }


# ── KNN 分类 ─────────────────────────────────────────────────────────────────

def run_knn(config: dict) -> dict:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

    n_samples = config.get("n_samples", 500)
    n_neighbors = config.get("n_neighbors", 5)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = _make_classification_dataset(n_samples, 2, 2, random_state)

    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "精确率": round(precision_score(y_test, y_pred, average="weighted"), 4),
            "召回率": round(recall_score(y_test, y_pred, average="weighted"), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "邻居数": n_neighbors,
        },
        "visualization": {
            "type": "confusion_matrix",
            "matrix": cm,
            "labels": [int(x) for x in sorted(set(y_test))],
        },
        "model_info": {
            "algorithm": "KNN",
            "n_neighbors": n_neighbors,
            "训练样本数": len(X_train),
            "测试样本数": len(X_test),
        },
    }


# ── 朴素贝叶斯 ────────────────────────────────────────────────────────────────

def run_naive_bayes(config: dict) -> dict:
    from sklearn.naive_bayes import GaussianNB
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

    n_samples = config.get("n_samples", 1000)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = _make_classification_dataset(n_samples, 2, 2, random_state)

    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "metrics": {
            "准确率": round(accuracy_score(y_test, y_pred), 4),
            "精确率": round(precision_score(y_test, y_pred, average="weighted"), 4),
            "召回率": round(recall_score(y_test, y_pred, average="weighted"), 4),
            "F1分数": round(f1_score(y_test, y_pred, average="weighted"), 4),
        },
        "visualization": {
            "type": "confusion_matrix",
            "matrix": cm,
            "labels": [int(x) for x in sorted(set(y_test))],
        },
        "model_info": {
            "algorithm": "Naive Bayes",
            "类先验概率": [round(float(p), 4) for p in model.class_prior_],
            "训练样本数": len(X_train),
            "测试样本数": len(X_test),
        },
    }


# ── PCA 降维 ─────────────────────────────────────────────────────────────────

def run_pca(config: dict) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.datasets import make_classification

    n_samples = config.get("n_samples", 500)
    n_features = config.get("n_features", 10)
    n_components = config.get("n_components", 2)
    random_state = config.get("random_state", 42)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        n_features = X.shape[1]
    else:
        X, _ = make_classification(n_samples=n_samples, n_features=n_features,
                                   n_informative=n_features, n_redundant=0,
                                   random_state=random_state)

    if config.get('preprocessing'):
        from sklearn.preprocessing import StandardScaler
        X = StandardScaler().fit_transform(X)

    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)

    explained_variance_ratio = pca.explained_variance_ratio_.tolist()
    cumulative_variance = float(np.sum(explained_variance_ratio))

    # 散点数据（降维后）
    scatter_data = [[round(float(x[0]), 4), round(float(x[1]), 4)] for x in X_reduced[:100]]

    return {
        "metrics": {
            "原始特征数": n_features,
            "降维后特征数": n_components,
            "累计解释方差": round(cumulative_variance, 4),
        },
        "visualization": {
            "type": "pca_scatter",
            "scatter": scatter_data,
            "explained_variance_ratio": [round(float(v), 4) for v in explained_variance_ratio],
        },
        "model_info": {
            "algorithm": "PCA",
            "n_components": n_components,
        },
    }


# ── DBSCAN 聚类 ──────────────────────────────────────────────────────────────

def run_dbscan(config: dict) -> dict:
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score

    n_samples = config.get("n_samples", 500)
    eps = config.get("eps", 0.5)
    min_samples = config.get("min_samples", 5)
    random_state = config.get("random_state", 42)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.values[:, :2]
    else:
        X, _ = _make_blobs_dataset(n_samples, 3, random_state)

    if config.get('preprocessing'):
        X, _ = preprocess_data(X, np.zeros(len(X)), config['preprocessing'])

    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    sil = silhouette_score(X, labels) if n_clusters > 1 and n_noise < len(X) else 0.0

    # 按簇分组
    clusters: list[list] = []
    for cluster_id in sorted(set(labels)):
        cluster_points = X[labels == cluster_id].tolist()
        clusters.append([[round(float(p[0]), 4), round(float(p[1]), 4)] for p in cluster_points[:50]])

    return {
        "algorithm": "DBSCAN",
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette_score": round(float(sil), 4),
        "eps": eps,
        "min_samples": min_samples,
        "visualization": {
            "type": "dbscan_clusters",
            "clusters": clusters,
        },
    }


# ── 交叉验证 ─────────────────────────────────────────────────────────────────

def run_cross_validation(config: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.datasets import make_classification

    cv = config.get("cv", 5)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    n_samples = config.get("n_samples", 1000)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = make_classification(n_samples=n_samples, n_features=4, n_informative=3,
                                   n_redundant=0, random_state=random_state)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(random_state=random_state, max_iter=500)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv)

    model.fit(X_train, y_train)
    test_score = model.score(X_test, y_test)

    return {
        "algorithm": "Cross Validation",
        "cv_folds": cv,
        "cv_scores": [round(float(s), 4) for s in cv_scores],
        "cv_mean": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "test_score": round(float(test_score), 4),
        "dataset": "generated" if not dataset_path else "uploaded",
    }


# ── ROC 曲线 ─────────────────────────────────────────────────────────────────

def run_roc_curve(config: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_curve, auc

    n_samples = config.get("n_samples", 1000)
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = _make_classification_dataset(n_samples, 2, 2, random_state)

    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(random_state=random_state, max_iter=500)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # 找最优阈值（Youden's J statistic）
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    optimal_threshold = float(thresholds[optimal_idx])

    # 采样点用于可视化
    n_points = min(100, len(fpr))
    step = max(1, len(fpr) // n_points)
    fpr_sample = [round(float(f), 4) for f in fpr[::step]]
    tpr_sample = [round(float(t), 4) for t in tpr[::step]]

    return {
        "algorithm": "ROC Curve",
        "auc": round(float(roc_auc), 4),
        "fpr": fpr_sample,
        "tpr": tpr_sample,
        "optimal_threshold": round(optimal_threshold, 4),
        "visualization": {
            "type": "roc_curve",
            "fpr": fpr_sample,
            "tpr": tpr_sample,
            "auc": round(float(roc_auc), 4),
        },
    }


# ── 学习曲线 ─────────────────────────────────────────────────────────────────

def run_learning_curve(config: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import learning_curve
    from sklearn.datasets import make_classification

    n_samples = config.get("n_samples", 1000)
    train_sizes = config.get("train_sizes", [0.1, 0.3, 0.5, 0.7, 1.0])
    test_size = config.get("test_size", 0.2)
    random_state = config.get("random_state", 42)
    cv = config.get("cv", 5)
    dataset_path = config.get("dataset_path")

    if dataset_path:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values.astype(int)
    else:
        X, y = make_classification(n_samples=n_samples, n_features=4, n_informative=3,
                                   n_redundant=0, random_state=random_state)

    if config.get('preprocessing'):
        X, y = preprocess_data(X, y, config['preprocessing'])

    model = LogisticRegression(random_state=random_state, max_iter=500)

    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X, y, train_sizes=train_sizes, cv=cv, n_jobs=-1
    )

    train_scores_mean = train_scores.mean(axis=1).tolist()
    train_scores_std = train_scores.std(axis=1).tolist()
    test_scores_mean = test_scores.mean(axis=1).tolist()
    test_scores_std = test_scores.std(axis=1).tolist()

    return {
        "algorithm": "Learning Curve",
        "train_sizes": [int(s) for s in train_sizes_abs],
        "train_scores_mean": [round(float(s), 4) for s in train_scores_mean],
        "train_scores_std": [round(float(s), 4) for s in train_scores_std],
        "test_scores_mean": [round(float(s), 4) for s in test_scores_mean],
        "test_scores_std": [round(float(s), 4) for s in test_scores_std],
        "visualization": {
            "type": "learning_curve",
            "train_sizes": [int(s) for s in train_sizes_abs],
            "train_scores_mean": [round(float(s), 4) for s in train_scores_mean],
            "train_scores_std": [round(float(s), 4) for s in train_scores_std],
            "test_scores_mean": [round(float(s), 4) for s in test_scores_mean],
            "test_scores_std": [round(float(s), 4) for s in test_scores_std],
        },
    }


# ── 分发入口 ──────────────────────────────────────────────────────────────────

ALGORITHM_RUNNERS = {
    "linear_regression": run_linear_regression,
    "logistic_regression": run_logistic_regression,
    "decision_tree": run_decision_tree,
    "random_forest": run_random_forest,
    "kmeans": run_kmeans,
    "svm": run_svm,
    "knn": run_knn,
    "naive_bayes": run_naive_bayes,
    "pca": run_pca,
    "dbscan": run_dbscan,
    "cross_validation": run_cross_validation,
    "roc_curve": run_roc_curve,
    "learning_curve": run_learning_curve,
}


def run_ml_algorithm(algorithm: str, config: dict) -> dict:
    """执行 ML 算法，返回 {metrics, visualization, model_info}"""
    runner = ALGORITHM_RUNNERS.get(algorithm)
    if runner is None:
        raise ValueError(f"不支持的算法: {algorithm}。支持: {list(ALGORITHM_RUNNERS.keys())}")
    return runner(config)
