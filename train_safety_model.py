import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_training_data(num_samples=5000):
    np.random.seed(42)
    X = []
    y = []
    for _ in range(num_samples):
        depth_map = np.random.uniform(0.1, 5.0, (16, 16))
        min_depth = np.min(depth_map)
        mean_depth = np.mean(depth_map)
        std_depth = np.std(depth_map)

        if min_depth < 0.5:
            v_label, w_label = 0.05, 0.5
        else:
            v_label, w_label = 0.2, 0.0

        X.append([min_depth, mean_depth, std_depth])
        y.append([v_label, w_label])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    split = int(0.8 * num_samples)
    return X[:split], y[:split], X[split:], y[split:]

class SafetyMLP(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=16, output_dim=2):
        super(SafetyMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train_model(model, X_train, y_train, X_test, y_test, epochs=50, lr=0.01):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    test_losses = []

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_test_t = torch.from_numpy(X_test)
    y_test_t = torch.from_numpy(y_test)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t)
            test_loss = criterion(test_outputs, y_test_t)
            test_losses.append(test_loss.item())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {loss.item():.6f} | Test Loss: {test_loss.item():.6f}")

    return train_losses, test_losses

if __name__ == "__main__":
    print("Generating synthetic training data...")
    X_train, y_train, X_test, y_test = generate_training_data(5000)
    print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    model = SafetyMLP()
    train_losses, test_losses = train_model(model, X_train, y_train, X_test, y_test, epochs=50, lr=0.01)
    torch.save(model.state_dict(), "safety_mlp.pth")
    print("Model saved.")

    model.eval()
    with torch.no_grad():
        for i in range(5):
            x_test = X_test[i]
            pred = model(torch.from_numpy(x_test)).numpy()
            true = y_test[i]
            print(f"Depth min={x_test[0]:.2f}m | Rule: v={true[0]:.2f}, w={true[1]:.2f} | Learned: v={pred[0]:.2f}, w={pred[1]:.2f}")

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(test_losses, label='Test Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Safety Filter MLP Training')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('training_curve.png', dpi=150)
    print("Training curve saved.")