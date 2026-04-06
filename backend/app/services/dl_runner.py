"""
Deep Learning 算法执行服务
支持常用深度学习算法的运行，返回指标和模型信息
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from typing import Dict, Any


def _get_device() -> torch.device:
    """获取设备，自适应选择: CUDA > MPS > CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')  # Apple Silicon GPU
    else:
        return torch.device('cpu')


def _get_device_info() -> dict:
    """获取设备详细信息"""
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
        return {
            "type": "cuda",
            "count": gpu_count,
            "name": gpu_name,
            "memory": f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB" if gpu_count > 0 else "N/A",
        }
    elif torch.backends.mps.is_available():
        return {
            "type": "mps",
            "count": 1,
            "name": "Apple Silicon GPU",
            "memory": "Shared with RAM",
        }
    else:
        return {
            "type": "cpu",
            "count": 1,
            "name": "CPU",
            "memory": "N/A",
        }


# ── MLP (Multi-Layer Perceptron) ─────────────────────────────────────────────

def run_mlp(config: dict) -> dict:
    """多层感知机分类器"""
    device = _get_device()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)
    hidden_dims = config.get('hidden_dims', [256, 128])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=100, shuffle=False
    )

    # 构建 MLP 模型
    layers = []
    in_dim = 784
    for h_dim in hidden_dims:
        layers.extend([nn.Linear(in_dim, h_dim), nn.ReLU()])
        in_dim = h_dim
    layers.append(nn.Linear(in_dim, 10))
    model = nn.Sequential(*layers).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练 - 记录每个epoch的历史
    train_losses = []
    train_accs = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for data, target in train_loader:
            data, target = data.view(-1, 784).to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

        avg_loss = epoch_loss / len(train_loader)
        acc = correct / total
        train_losses.append(round(avg_loss, 4))
        train_accs.append(round(acc, 4))

    # 评估
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []
    num_classes = 10

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.view(-1, 784).to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            test_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_targets.extend(target.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    accuracy = correct / total
    avg_loss = test_loss / len(test_loader)

    # 计算混淆矩阵
    confusion = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_targets, all_preds):
        confusion[t][p] += 1

    # 计算每类的ROC (One-vs-Rest)
    fpr_dict = {}
    tpr_dict = {}
    for c in range(num_classes):
        binary_targets = [1 if t == c else 0 for t in all_targets]
        binary_probs = [p[c] for p in all_probs]
        # 计算ROC曲线
        sorted_indices = sorted(range(len(binary_probs)), key=lambda i: binary_probs[i], reverse=True)
        tps = sum(binary_targets)
        fps = len(binary_targets) - tps
        if tps == 0 or fps == 0:
            fpr_dict[c] = [0.0, 1.0]
            tpr_dict[c] = [0.0, 1.0]
            continue
        tpr_cum = []
        fpr_cum = []
        tp = 0
        fp = 0
        for i in sorted_indices:
            if binary_targets[i]:
                tp += 1
            else:
                fp += 1
            tpr_cum.append(tp / tps)
            fpr_cum.append(fp / fps)
        fpr_dict[c] = fpr_cum + [1.0]
        tpr_dict[c] = tpr_cum + [1.0]

    # 宏平均ROC
    macro_fpr = [i / 100.0 for i in range(101)]
    macro_tpr = []
    for fp_rate in macro_fpr:
        tprs = []
        for c in range(num_classes):
            idx = 0
            for i, fpr in enumerate(fpr_dict[c]):
                if fpr >= fp_rate:
                    idx = i
                    break
            tprs.append(tpr_dict[c][idx] if idx < len(tpr_dict[c]) else tpr_dict[c][-1])
        macro_tpr.append(sum(tprs) / num_classes)

    return {
        "metrics": {
            "accuracy": round(accuracy, 4),
            "final_loss": round(avg_loss, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device),
            "hidden_dims": hidden_dims,
            "epochs": epochs,
        },
        "visualization": [
            {
                "type": "training_history",
                "train_losses": train_losses,
                "train_accs": train_accs,
                "epochs": list(range(1, epochs + 1)),
            },
            {
                "type": "confusion_matrix",
                "matrix": confusion,
                "labels": [str(i) for i in range(num_classes)],
            },
            {
                "type": "roc_curve",
                "fpr": macro_fpr,
                "tpr": macro_tpr,
                "auc": round(sum(macro_tpr) / len(macro_tpr), 4),
            },
        ]
    }


# ── CNN (Convolutional Neural Network) ───────────────────────────────────────

class SimpleCNN(nn.Module):
    """简单 CNN 模型 (LeNet 风格)"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 14 * 14)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def run_cnn(config: dict) -> dict:
    """卷积神经网络分类器"""
    device = _get_device()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = config.get('dataset', 'mnist')  # mnist or cifar10
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)

    if dataset == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, transform=transform, download=True
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, transform=transform
        )
        num_classes = 10
        img_channels = 3
    else:
        train_dataset = torchvision.datasets.MNIST(
            root='./data', train=True, transform=transform, download=True
        )
        test_dataset = torchvision.datasets.MNIST(
            root='./data', train=False, transform=transform
        )
        num_classes = 10
        img_channels = 1

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=100, shuffle=False
    )

    # 构建 CNN 模型
    class CNN(nn.Module):
        def __init__(self):
            super(CNN, self).__init__()
            self.conv1 = nn.Conv2d(img_channels, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(64 * 7 * 7, 128) if dataset == 'mnist' else nn.Linear(64 * 8 * 8, 128)
            self.fc2 = nn.Linear(128, num_classes)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            if dataset == 'mnist':
                x = x.view(-1, 64 * 7 * 7)
            else:
                x = x.view(-1, 64 * 8 * 8)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练 - 记录每个epoch的历史
    train_losses = []
    train_accs = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

        avg_loss = epoch_loss / len(train_loader)
        acc = correct / total
        train_losses.append(round(avg_loss, 4))
        train_accs.append(round(acc, 4))

    # 评估
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = correct / total
    avg_loss = test_loss / len(test_loader)

    # 评估 - 收集预测和概率用于可视化
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_targets.extend(target.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    # 计算混淆矩阵
    confusion = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_targets, all_preds):
        confusion[t][p] += 1

    # 计算宏平均ROC
    fpr_dict = {}
    tpr_dict = {}
    for c in range(num_classes):
        binary_targets = [1 if t == c else 0 for t in all_targets]
        binary_probs = [p[c] for p in all_probs]
        sorted_indices = sorted(range(len(binary_probs)), key=lambda i: binary_probs[i], reverse=True)
        tps = sum(binary_targets)
        fps = len(binary_targets) - tps
        if tps == 0 or fps == 0:
            fpr_dict[c] = [0.0, 1.0]
            tpr_dict[c] = [0.0, 1.0]
            continue
        tpr_cum = []
        fpr_cum = []
        tp = 0
        fp = 0
        for i in sorted_indices:
            if binary_targets[i]:
                tp += 1
            else:
                fp += 1
            tpr_cum.append(tp / tps)
            fpr_cum.append(fp / fps)
        fpr_dict[c] = fpr_cum + [1.0]
        tpr_dict[c] = tpr_cum + [1.0]

    macro_fpr = [i / 100.0 for i in range(101)]
    macro_tpr = []
    for fp_rate in macro_fpr:
        tprs = []
        for c in range(num_classes):
            idx = 0
            for i, fpr in enumerate(fpr_dict[c]):
                if fpr >= fp_rate:
                    idx = i
                    break
            tprs.append(tpr_dict[c][idx] if idx < len(tpr_dict[c]) else tpr_dict[c][-1])
        macro_tpr.append(sum(tprs) / num_classes)

    return {
        "metrics": {
            "accuracy": round(accuracy, 4),
            "final_loss": round(avg_loss, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device),
            "dataset": dataset,
            "epochs": epochs,
        },
        "visualization": [
            {
                "type": "training_history",
                "train_losses": train_losses,
                "train_accs": train_accs,
                "epochs": list(range(1, epochs + 1)),
            },
            {
                "type": "confusion_matrix",
                "matrix": confusion,
                "labels": [str(i) for i in range(num_classes)],
            },
            {
                "type": "roc_curve",
                "fpr": macro_fpr,
                "tpr": macro_tpr,
                "auc": round(sum(macro_tpr) / len(macro_tpr), 4),
            },
        ]
    }


# ── LSTM (Long Short-Term Memory) ────────────────────────────────────────────

class SimpleLSTM(nn.Module):
    """简单 LSTM 序列分类模型"""
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=2):
        super(SimpleLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


def run_lstm(config: dict) -> dict:
    """LSTM 序列分类器"""
    device = _get_device()

    seq_len = config.get('seq_len', 50)
    num_classes = config.get('num_classes', 2)
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)
    hidden_size = config.get('hidden_size', 64)
    num_layers = config.get('num_layers', 2)

    # 生成序列数据
    torch.manual_seed(42)
    num_samples = 1000

    # 生成随机序列数据
    X = torch.randn(num_samples, seq_len, 1)
    # 生成分类标签（基于简单规则）
    y = torch.randint(0, num_classes, (num_samples,))

    # 划分训练测试集
    train_size = int(0.8 * num_samples)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 构建 LSTM 模型
    model = SimpleLSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练 - 记录每个epoch的历史
    train_losses = []
    train_accs = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

        avg_loss = epoch_loss / len(train_loader)
        acc = correct / total
        train_losses.append(round(avg_loss, 4))
        train_accs.append(round(acc, 4))

    # 评估
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = correct / total
    avg_loss = test_loss / len(test_loader)

    # 评估 - 收集预测和概率用于可视化
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_targets.extend(target.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    # 计算混淆矩阵
    confusion = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_targets, all_preds):
        confusion[t][p] += 1

    # 计算ROC曲线 (二分类直接计算)
    if num_classes == 2:
        binary_targets = all_targets
        binary_probs = [p[1] for p in all_probs]
        sorted_indices = sorted(range(len(binary_probs)), key=lambda i: binary_probs[i], reverse=True)
        tps = sum(binary_targets)
        fps = len(binary_targets) - tps
        if tps > 0 and fps > 0:
            tpr_cum = []
            fpr_cum = []
            tp = 0
            fp = 0
            for i in sorted_indices:
                if binary_targets[i]:
                    tp += 1
                else:
                    fp += 1
                tpr_cum.append(tp / tps)
                fpr_cum.append(fp / fps)
            fpr = fpr_cum + [1.0]
            tpr = tpr_cum + [1.0]
            auc = round(sum(tpr) / len(tpr), 4)
        else:
            fpr = [0.0, 1.0]
            tpr = [0.0, 1.0]
            auc = 0.5
    else:
        # 多分类计算宏平均ROC
        fpr_dict = {}
        tpr_dict = {}
        for c in range(num_classes):
            binary_targets = [1 if t == c else 0 for t in all_targets]
            binary_probs = [p[c] for p in all_probs]
            sorted_indices = sorted(range(len(binary_probs)), key=lambda i: binary_probs[i], reverse=True)
            tps = sum(binary_targets)
            fps = len(binary_targets) - tps
            if tps == 0 or fps == 0:
                fpr_dict[c] = [0.0, 1.0]
                tpr_dict[c] = [0.0, 1.0]
                continue
            tpr_cum = []
            fpr_cum = []
            tp = 0
            fp = 0
            for i in sorted_indices:
                if binary_targets[i]:
                    tp += 1
                else:
                    fp += 1
                tpr_cum.append(tp / tps)
                fpr_cum.append(fp / fps)
            fpr_dict[c] = fpr_cum + [1.0]
            tpr_dict[c] = tpr_cum + [1.0]

        macro_fpr = [i / 100.0 for i in range(101)]
        macro_tpr = []
        for fp_rate in macro_fpr:
            tprs = []
            for c in range(num_classes):
                idx = 0
                for i, fpr_val in enumerate(fpr_dict[c]):
                    if fpr_val >= fp_rate:
                        idx = i
                        break
                tprs.append(tpr_dict[c][idx] if idx < len(tpr_dict[c]) else tpr_dict[c][-1])
            macro_tpr.append(sum(tprs) / num_classes)
        fpr = macro_fpr
        tpr = macro_tpr
        auc = round(sum(macro_tpr) / len(macro_tpr), 4)

    return {
        "metrics": {
            "accuracy": round(accuracy, 4),
            "final_loss": round(avg_loss, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "epochs": epochs,
        },
        "visualization": [
            {
                "type": "training_history",
                "train_losses": train_losses,
                "train_accs": train_accs,
                "epochs": list(range(1, epochs + 1)),
            },
            {
                "type": "confusion_matrix",
                "matrix": confusion,
                "labels": [str(i) for i in range(num_classes)],
            },
            {
                "type": "roc_curve",
                "fpr": fpr,
                "tpr": tpr,
                "auc": auc,
            },
        ]
    }


# ── Transformer ───────────────────────────────────────────────────────────────

class SimpleTransformer(nn.Module):
    """简单 Transformer 模型用于加法任务"""
    def __init__(self, input_dim=16, d_model=64, nhead=4, num_layers=2, num_classes=1):
        super(SimpleTransformer, self).__init__()
        self.embedding = nn.Linear(1, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(100, 1, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len)
        x = x.unsqueeze(-1)  # (batch, seq_len, 1)
        x = self.embedding(x)  # (batch, seq_len, d_model)
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)  # 全局平均
        x = self.fc(x)
        return x


def run_transformer(config: dict) -> dict:
    """Transformer 加法模型"""
    device = _get_device()

    seq_len = config.get('seq_len', 10)
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)
    d_model = config.get('d_model', 64)

    # 生成加法任务数据: 两个数的和
    torch.manual_seed(42)
    num_samples = 5000

    # 生成两个数，任务是预测它们的和
    a = torch.randint(0, 50, (num_samples, seq_len // 2))
    b = torch.randint(0, 50, (num_samples, seq_len // 2))
    # 合并为一个序列 [a | b]
    x = torch.cat([a, b], dim=1).float()
    y = (a.sum(dim=1) + b.sum(dim=1)).float().unsqueeze(1)

    # 归一化
    x = x / 100.0

    # 划分数据集
    train_size = int(0.8 * num_samples)
    X_train, X_test = x[:train_size], x[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 构建模型
    model = SimpleTransformer(input_dim=seq_len, d_model=d_model).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

    # 评估
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            total_loss += loss.item()
            # 预测正确：误差小于 0.5
            correct += ((outputs - target).abs() < 0.5).sum().item()
            total += target.size(0)

    avg_loss = total_loss / len(test_loader)
    accuracy = correct / total

    return {
        "metrics": {
            "accuracy": round(accuracy, 4),
            "final_loss": round(avg_loss, 4),
            "mse": round(avg_loss, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device),
            "d_model": d_model,
            "seq_len": seq_len,
            "epochs": epochs,
        }
    }


# ── GAN (Generative Adversarial Network) ────────────────────────────────────

class Generator(nn.Module):
    """DCGAN 生成器"""
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    """DCGAN 判别器"""
    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x.view(-1, 784))


def run_gan(config: dict) -> dict:
    """DCGAN 生成对抗网络"""
    device = _get_device()

    latent_dim = config.get('latent_dim', 100)
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.0002)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 构建模型
    generator = Generator(latent_dim).to(device)
    discriminator = Discriminator().to(device)

    g_optimizer = torch.optim.Adam(generator.parameters(), lr=lr)
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr)
    criterion = nn.BCELoss()

    # 训练
    g_losses = []
    d_losses = []

    generator.train()
    discriminator.train()

    for epoch in range(epochs):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        for real_data, _ in dataloader:
            batch_size_curr = real_data.size(0)
            real_data = real_data.to(device)

            # 训练判别器
            discriminator.zero_grad()
            real_labels = torch.ones(batch_size_curr, 1).to(device)
            fake_labels = torch.zeros(batch_size_curr, 1).to(device)

            real_output = discriminator(real_data)
            d_loss_real = criterion(real_output, real_labels)

            z = torch.randn(batch_size_curr, latent_dim).to(device)
            fake_data = generator(z)
            fake_output = discriminator(fake_data.detach())
            d_loss_fake = criterion(fake_output, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_optimizer.step()

            # 训练生成器
            generator.zero_grad()
            z = torch.randn(batch_size_curr, latent_dim).to(device)
            fake_data = generator(z)
            fake_output = discriminator(fake_data)
            g_loss = criterion(fake_output, real_labels)
            g_loss.backward()
            g_optimizer.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()

        g_losses.append(epoch_g_loss / len(dataloader))
        d_losses.append(epoch_d_loss / len(dataloader))

    # 生成样本统计
    generator.eval()
    with torch.no_grad():
        z = torch.randn(16, latent_dim).to(device)
        fake_samples = generator(z)
        sample_mean = float(fake_samples.mean().item())
        sample_std = float(fake_samples.std().item())

    return {
        "metrics": {
            "final_g_loss": round(g_losses[-1], 4),
            "final_d_loss": round(d_losses[-1], 4),
            "generated_sample_mean": round(sample_mean, 4),
            "generated_sample_std": round(sample_std, 4),
        },
        "model_info": {
            "g_params": sum(p.numel() for p in generator.parameters()),
            "d_params": sum(p.numel() for p in discriminator.parameters()),
            "device": str(device),
            "latent_dim": latent_dim,
            "epochs": epochs,
        },
        "visualization": {
            "type": "training_history",
            "train_losses": [round(l, 4) for l in g_losses],
            "train_accs": [],  # GAN 没有准确率指标
            "epochs": list(range(1, epochs + 1)),
        }
    }


# ── Diffusion (DDPM) ─────────────────────────────────────────────────────────

class SimpleDiffusion(nn.Module):
    """简化版 DDPM 扩散模型"""
    def __init__(self, in_dim=784, hidden_dim=256, num_steps=100):
        super(SimpleDiffusion, self).__init__()
        self.num_steps = num_steps
        self.beta_start = 0.0001
        self.beta_end = 0.02

        self.beta = torch.linspace(self.beta_start, self.beta_end, num_steps)
        self.alpha = 1 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

        self.net = nn.Sequential(
            nn.Linear(in_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim)
        )

    def forward(self, x, t):
        # 添加噪声
        alpha_bar_t = self.alpha_bar[t].view(-1, 1)
        noise = torch.randn_like(x)
        x_noisy = torch.sqrt(alpha_bar_t) * x + torch.sqrt(1 - alpha_bar_t) * noise
        # 预测噪声
        t_input = t.float().view(-1, 1) / self.num_steps
        x_input = torch.cat([x_noisy, t_input], dim=1)
        return self.net(x_input), noise

    @torch.no_grad()
    def sample(self, shape, device):
        """DDPM 采样"""
        x = torch.randn(shape).to(device)
        for t in range(self.num_steps - 1, -1, -1):
            t_batch = torch.full((shape[0],), t, dtype=torch.long).to(device)
            alpha_t = self.alpha[t]
            alpha_bar_t = self.alpha_bar[t]
            beta_t = self.beta[t]

            # 简化采样
            predicted_noise = self.forward(x, t_batch)[0]
            x = (x - beta_t * predicted_noise / torch.sqrt(1 - alpha_bar_t)) / torch.sqrt(alpha_t)
            if t > 0:
                x = x + torch.sqrt(beta_t) * torch.randn_like(x)
        return x


def run_diffusion(config: dict) -> dict:
    """DDPM 扩散模型"""
    device = _get_device()

    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)
    num_steps = config.get('num_steps', 100)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 构建模型
    model = SimpleDiffusion(in_dim=784, hidden_dim=256, num_steps=num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练
    model.train()
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        for data, _ in dataloader:
            data = data.view(-1, 784).to(device)
            batch_size_curr = data.size(0)

            # 随机时间步
            t = torch.randint(0, num_steps, (batch_size_curr,)).to(device)

            predicted_noise, noise = model(data, t)
            loss = nn.MSELoss()(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)

    # 采样
    model.eval()
    with torch.no_grad():
        generated = model.sample((16, 784), device)
        sample_mean = float(generated.mean().item())
        sample_std = float(generated.std().item())

    return {
        "metrics": {
            "final_loss": round(losses[-1], 4),
            "generated_sample_mean": round(sample_mean, 4),
            "generated_sample_std": round(sample_std, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device),
            "num_steps": num_steps,
            "epochs": epochs,
        },
        "training_curves": {
            "loss": [round(l, 4) for l in losses],
        }
    }


# ── Optimizer Comparison ─────────────────────────────────────────────────────

class ComparisonMLP(nn.Module):
    """用于比较的简单 MLP"""
    def __init__(self):
        super(ComparisonMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


def run_optimizer_comparison(config: dict) -> dict:
    """SGD vs Adam 优化器比较"""
    device = _get_device()

    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.01)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, transform=transform
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False)

    results = {}

    for optimizer_name in ['sgd', 'adam']:
        # 创建新模型
        model = ComparisonMLP().to(device)
        criterion = nn.CrossEntropyLoss()

        if optimizer_name == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        train_losses = []
        test_accuracies = []

        # 训练
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            for data, target in train_loader:
                data, target = data.view(-1, 784).to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            train_losses.append(epoch_loss / len(train_loader))

            # 测试准确率
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.view(-1, 784).to(device), target.to(device)
                    outputs = model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
            test_accuracies.append(correct / total)

        results[optimizer_name] = {
            "final_train_loss": round(train_losses[-1], 4),
            "final_test_accuracy": round(test_accuracies[-1], 4),
            "best_test_accuracy": round(max(test_accuracies), 4),
            "train_losses": [round(l, 4) for l in train_losses],
            "test_accuracies": [round(a, 4) for a in test_accuracies],
        }

    # 找出更好的优化器
    better_optimizer = 'sgd' if results['sgd']['best_test_accuracy'] > results['adam']['best_test_accuracy'] else 'adam'

    return {
        "metrics": {
            "sgd_accuracy": results['sgd']['final_test_accuracy'],
            "adam_accuracy": results['adam']['final_test_accuracy'],
            "sgd_final_loss": results['sgd']['final_train_loss'],
            "adam_final_loss": results['adam']['final_train_loss'],
            "better_optimizer": better_optimizer,
        },
        "model_info": {
            "total_params": sum(p.numel() for p in ComparisonMLP().parameters()),
            "device": str(device),
            "epochs": epochs,
            "lr": lr,
        },
        "comparison": {
            "sgd": results['sgd'],
            "adam": results['adam'],
        }
    }


# ── LR Scheduler ──────────────────────────────────────────────────────────────

def run_lr_scheduler(config: dict) -> dict:
    """学习率调度实验（占位实现）"""
    device = _get_device()
    return {
        "metrics": {
            "status": "placeholder",
            "message": "学习率调度实验待实现",
        },
        "model_info": {
            "device": str(device),
            "scheduler_type": config.get('scheduler_type', 'cosine'),
        }
    }


# ── Regularization ────────────────────────────────────────────────────────────

def run_regularization(config: dict) -> dict:
    """正则化对比实验（占位实现）"""
    device = _get_device()
    return {
        "metrics": {
            "status": "placeholder",
            "message": "正则化对比实验待实现",
        },
        "model_info": {
            "device": str(device),
            "dropout_rates": config.get('dropout_rates', []),
        }
    }


# ── VAE (Variational Autoencoder) ─────────────────────────────────────────────

class VAE(nn.Module):
    """变分自编码器"""
    def __init__(self, input_dim=784, hidden_dim=256, latent_dim=32):
        super(VAE, self).__init__()
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    """VAE 损失函数 = 重构损失 + KL 散度"""
    recon_loss = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss


def run_vae(config: dict) -> dict:
    """变分自编码器"""
    device = _get_device()
    device_info = _get_device_info()

    latent_dim = config.get('latent_dim', 32)
    hidden_dim = config.get('hidden_dim', 256)
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = VAE(input_dim=784, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练
    model.train()
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for data, _ in dataloader:
            data = data.view(-1, 784).to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(data)
            loss = vae_loss(recon, data, mu, logvar)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        losses.append(round(avg_loss, 4))

    # 生成样本
    model.eval()
    with torch.no_grad():
        z = torch.randn(16, latent_dim).to(device)
        generated = model.decoder(z)
        recon_mean = float(generated.mean().item())
        recon_std = float(generated.std().item())

    return {
        "metrics": {
            "final_loss": losses[-1] if losses else 0,
            "generated_mean": round(recon_mean, 4),
            "generated_std": round(recon_std, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": device_info,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
        },
        "visualization": {
            "type": "training_history",
            "train_losses": losses,
            "train_accs": [],  # VAE 是生成模型，没有准确率
            "epochs": list(range(1, epochs + 1)),
        }
    }


# ── U-Net ─────────────────────────────────────────────────────────────────────

class UNetBlock(nn.Module):
    """U-Net 基础块"""
    def __init__(self, in_ch, out_ch):
        super(UNetBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class SimpleUNet(nn.Module):
    """简化版 U-Net 用于图像分割"""
    def __init__(self, in_channels=1, out_channels=1, features=[64, 128, 256]):
        super(SimpleUNet, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        # 编码器（下采样）
        in_ch = in_channels
        for feature in features:
            self.downs.append(UNetBlock(in_ch, feature))
            in_ch = feature

        # 瓶颈层
        self.bottleneck = UNetBlock(features[-1], features[-1] * 2)

        # 解码器（上采样）
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, 2, stride=2)
            )
            self.ups.append(UNetBlock(feature * 2, feature))

        # 输出层
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skip_connections[idx // 2]
            x = torch.cat([skip, x], dim=1)
            x = self.ups[idx + 1](x)
        return self.final_conv(x)


def run_unet(config: dict) -> dict:
    """U-Net 图像分割"""
    device = _get_device()
    device_info = _get_device_info()

    batch_size = config.get('batch_size', 4)
    epochs = config.get('epochs', 5)
    lr = config.get('lr', 0.001)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # 使用 MNIST 数据集
    dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )

    # 创建简单的二分类分割任务：将数字区域作为前景
    class SegmentationDataset(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            # 创建分割掩码：数字区域为1，背景为0
            mask = (img > 0.5).float()
            return img, mask

        def __len__(self):
            return len(self.dataset)

    dataloader = torch.utils.data.DataLoader(
        SegmentationDataset(dataset), batch_size=batch_size, shuffle=True
    )

    model = SimpleUNet(in_channels=1, out_channels=1, features=[32, 64, 128]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # 训练
    model.train()
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        losses.append(round(avg_loss, 4))

    # 计算分割准确率
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = (torch.sigmoid(output) > 0.5).float()
            correct += (pred == target).sum().item()
            total += target.numel()
    accuracy = correct / total if total > 0 else 0

    return {
        "metrics": {
            "final_loss": losses[-1] if losses else 0,
            "segmentation_accuracy": round(accuracy, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": device_info,
            "epochs": epochs,
            "architecture": "U-Net",
        },
        "visualization": {
            "type": "training_history",
            "train_losses": losses,
            "train_accs": [],  # U-Net 分割任务用 accuracy 指标替代
            "epochs": list(range(1, epochs + 1)),
        }
    }


# ── Siamese Network ────────────────────────────────────────────────────────────

class SiameseNetwork(nn.Module):
    """孪生网络用于相似度学习"""
    def __init__(self, input_dim=784, hidden_dim=256, output_dim=128):
        super(SiameseNetwork, self).__init__()
        # 共享特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
        )

    def forward_one(self, x):
        return self.feature_extractor(x)

    def forward(self, x1, x2):
        feat1 = self.forward_one(x1)
        feat2 = self.forward_one(x2)
        return feat1, feat2


def contrastive_loss(feat1, feat2, label, margin=1.0):
    """对比损失"""
    distance = torch.abs(feat1 - feat2).mean(dim=1)
    loss = (label * distance.pow(2) + (1 - label) * torch.clamp(margin - distance, min=0.0).pow(2)).mean()
    return loss


def run_siamese(config: dict) -> dict:
    """孪生网络相似度学习"""
    device = _get_device()
    device_info = _get_device_info()

    hidden_dim = config.get('hidden_dim', 256)
    output_dim = config.get('output_dim', 128)
    batch_size = config.get('batch_size', 64)
    epochs = config.get('epochs', 10)
    lr = config.get('lr', 0.001)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = torchvision.datasets.MNIST(
        root='./data', train=True, transform=transform, download=True
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SiameseNetwork(input_dim=784, hidden_dim=hidden_dim, output_dim=output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练
    model.train()
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for data, labels in dataloader:
            data = data.view(-1, 784).to(device)
            # 创建配对：相同标签为正对，不同标签为负对
            batch_size_curr = data.size(0)
            # 简单配对：与下一个样本配对
            pairs_same = data[:batch_size_curr // 2]
            pairs_diff = data[batch_size_curr // 2:]
            # 确保配对数量一致
            min_size = min(pairs_same.size(0), pairs_diff.size(0))
            pairs_same = pairs_same[:min_size]
            pairs_diff = pairs_diff[:min_size]
            # 创建标签：正对=1，负对=0
            labels1 = labels[:min_size].to(device)
            labels2 = labels[min_size:2*min_size].to(device) if len(labels) >= 2*min_size else labels[:min_size].to(device)
            pair_labels = (labels1 == labels2).float()

            optimizer.zero_grad()
            feat1, feat2 = model(pairs_same, pairs_diff)
            loss = contrastive_loss(feat1, feat2, pair_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        losses.append(round(avg_loss, 4))

    # 计算配对准确率
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, labels in dataloader:
            data = data.view(-1, 784).to(device)
            batch_size_curr = data.size(0)
            min_size = min(batch_size_curr // 2, 32)
            pairs_same = data[:min_size]
            pairs_diff = data[min_size:2*min_size] if batch_size_curr >= 2*min_size else data[:min_size]
            labels1 = labels[:min_size].to(device)
            labels2 = labels[min_size:2*min_size].to(device) if len(labels) >= 2*min_size else labels[:min_size].to(device)
            pair_labels = (labels1 == labels2).float()

            feat1, feat2 = model(pairs_same, pairs_diff)
            distance = torch.abs(feat1 - feat2).mean(dim=1)
            predictions = (distance < 0.5).float()
            correct += (predictions == pair_labels).sum().item()
            total += pair_labels.size(0)
            break  # 只用第一批评估
    accuracy = correct / total if total > 0 else 0

    return {
        "metrics": {
            "final_loss": losses[-1] if losses else 0,
            "pair_accuracy": round(accuracy, 4),
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": device_info,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "epochs": epochs,
        },
        "visualization": {
            "type": "training_history",
            "train_losses": losses,
            "train_accs": [],  # Siamese 用 pair_accuracy 替代
            "epochs": list(range(1, epochs + 1)),
        }
    }


# ── 分发入口 ──────────────────────────────────────────────────────────────────

ALGORITHM_RUNNERS = {
    "mlp": run_mlp,
    "cnn": run_cnn,
    "lstm": run_lstm,
    "transformer": run_transformer,
    "gan": run_gan,
    "diffusion": run_diffusion,
    "optimizer_comparison": run_optimizer_comparison,
    "lr_scheduler": run_lr_scheduler,
    "regularization": run_regularization,
    "vae": run_vae,
    "unet": run_unet,
    "siamese": run_siamese,
}


def run_dl_algorithm(algorithm: str, config: dict) -> dict:
    """执行深度学习算法，返回 {metrics, model_info, ...}"""
    runner = ALGORITHM_RUNNERS.get(algorithm)
    if runner is None:
        raise ValueError(f"不支持的算法: {algorithm}。支持: {list(ALGORITHM_RUNNERS.keys())}")
    return runner(config)
