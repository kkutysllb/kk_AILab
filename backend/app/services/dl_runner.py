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
    """获取设备，优先使用 CUDA"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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

    # 训练
    model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.view(-1, 784).to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    # 评估
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.view(-1, 784).to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = correct / total
    avg_loss = test_loss / len(test_loader)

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
        }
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

    # 训练
    model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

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
        }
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

    # 训练
    model.train()
    for epoch in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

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
        }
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
        "training_curves": {
            "g_loss": [round(l, 4) for l in g_losses],
            "d_loss": [round(l, 4) for l in d_losses],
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
}


def run_dl_algorithm(algorithm: str, config: dict) -> dict:
    """执行深度学习算法，返回 {metrics, model_info, ...}"""
    runner = ALGORITHM_RUNNERS.get(algorithm)
    if runner is None:
        raise ValueError(f"不支持的算法: {algorithm}。支持: {list(ALGORITHM_RUNNERS.keys())}")
    return runner(config)
