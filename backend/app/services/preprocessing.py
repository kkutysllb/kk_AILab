"""
数据预处理服务
支持缺失值填充、标准化/归一化、数据分割
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split


class PreprocessingService:
    """数据预处理服务"""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[Any] = None
        self.feature_columns: list = []
        self.target_column: str = ""

    def set_target(self, target_column: str):
        """设置目标列"""
        self.target_column = target_column
        if target_column in self.df.columns:
            self.feature_columns = [c for c in self.df.columns if c != target_column]
        else:
            self.feature_columns = self.df.columns.tolist()

    def handle_missing_values(
        self,
        strategy: str = "mean",
        fill_value: Optional[float] = None
    ) -> "PreprocessingService":
        """
        处理缺失值

        Args:
            strategy: "mean", "median", "most_frequent", "constant"
            fill_value: 当 strategy="constant" 时的填充值
        """
        if strategy == "constant" and fill_value is not None:
            self.df = self.df.fillna(fill_value)
        else:
            self.imputer = SimpleImputer(strategy=strategy)
            if self.target_column:
                X = self.df[self.feature_columns]
                X_imputed = pd.DataFrame(
                    self.imputer.fit_transform(X),
                    columns=self.feature_columns,
                    index=X.index
                )
                self.df = pd.concat([X_imputed, self.df[self.target_column]], axis=1)
            else:
                self.df = pd.DataFrame(
                    self.imputer.fit_transform(self.df),
                    columns=self.df.columns,
                    index=self.df.index
                )
        return self

    def normalize(
        self,
        method: str = "standard",
        feature_range: Tuple[float, float] = (0, 1)
    ) -> "PreprocessingService":
        """
        标准化/归一化

        Args:
            method: "standard" (StandardScaler) 或 "minmax" (MinMaxScaler)
            feature_range: 当 method="minmax" 时的目标范围
        """
        if method == "standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler(feature_range=feature_range)

        if self.target_column:
            X = self.df[self.feature_columns]
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X),
                columns=self.feature_columns,
                index=X.index
            )
            self.df = pd.concat([X_scaled, self.df[self.target_column]], axis=1)
        else:
            self.df = pd.DataFrame(
                self.scaler.fit_transform(self.df),
                columns=self.df.columns,
                index=self.df.index
            )
        return self

    def split_data(
        self,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        分割训练集和测试集

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        if self.target_column and self.target_column in self.df.columns:
            X = self.df[self.feature_columns]
            y = self.df[self.target_column]
        else:
            raise ValueError("需要先设置目标列才能分割数据")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        return X_train, X_test, y_train, y_test

    def get_processed_data(self) -> pd.DataFrame:
        """获取处理后的数据"""
        return self.df

    def to_csv(self, path: str, index: bool = False):
        """保存到 CSV"""
        self.df.to_csv(path, index=index)

    def to_json(self, path: str, orient: str = "records"):
        """保存到 JSON"""
        self.df.to_json(path, orient=orient)


def preprocess_dataset(
    data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    预处理数据集的入口函数

    Args:
        data: {
            "file_path": str,           # 数据文件路径
            "target_column": str,       # 目标列名
            "missing_strategy": str,     # 缺失值处理策略
            "fill_value": float,        # 常量填充值
            "normalize_method": str,    # 标准化方法
            "test_size": float,         # 测试集比例
        }

    Returns:
        {
            "preprocessed_path": str,    # 预处理后的数据路径
            "train_path": str,          # 训练集路径
            "test_path": str,           # 测试集路径
            "feature_columns": list,
            "target_column": str,
            "train_size": int,
            "test_size": int,
        }
    """
    from pathlib import Path

    file_path = data.get("file_path")
    target_column = data.get("target_column")
    missing_strategy = data.get("missing_strategy", "mean")
    fill_value = data.get("fill_value")
    normalize_method = data.get("normalize_method", "standard")
    test_size = data.get("test_size", 0.2)

    # 加载数据
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif file_path.endswith(".json"):
        df = pd.read_json(file_path)
    elif file_path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")

    # 创建预处理服务
    service = PreprocessingService(df)

    # 设置目标列
    if target_column and target_column in df.columns:
        service.set_target(target_column)

    # 处理缺失值
    if missing_strategy and missing_strategy != "none":
        service.handle_missing_values(strategy=missing_strategy, fill_value=fill_value)

    # 标准化/归一化
    if normalize_method and normalize_method != "none":
        service.normalize(method=normalize_method)

    # 保存预处理后的完整数据
    output_dir = Path(file_path).parent / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_path = output_dir / f"{Path(file_path).stem}_processed.csv"
    service.to_csv(str(processed_path))

    # 分割数据
    if target_column and target_column in df.columns:
        X_train, X_test, y_train, y_test = service.split_data(test_size=test_size)

        train_df = pd.concat([X_train, y_train], axis=1)
        test_df = pd.concat([X_test, y_test], axis=1)

        train_path = output_dir / f"{Path(file_path).stem}_train.csv"
        test_path = output_dir / f"{Path(file_path).stem}_test.csv"

        train_df.to_csv(str(train_path), index=False)
        test_df.to_csv(str(test_path), index=False)

        return {
            "preprocessed_path": str(processed_path),
            "train_path": str(train_path),
            "test_path": str(test_path),
            "feature_columns": service.feature_columns,
            "target_column": service.target_column,
            "train_size": len(train_df),
            "test_size": len(test_df),
        }

    return {
        "preprocessed_path": str(processed_path),
        "feature_columns": service.feature_columns,
        "target_column": "",
    }
