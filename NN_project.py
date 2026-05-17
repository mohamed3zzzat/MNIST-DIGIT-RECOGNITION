import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ==========================================
# 1. DATA PREPROCESSING & PARTITIONING
# ==========================================
# Define image transformations and scaling/normalization
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Scale pixels to [-1, 1] range
])

# Download and split the dataset into Training and Testing sets
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# Initialize DataLoaders for batching and shuffling
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Setup device configuration (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. MODEL ARCHITECTURES (Multilayer Perceptrons)
# ==========================================

# Experiment 1: Baseline Architecture (2 Hidden Layers)
class MLP_Exp1(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 256), # Input Layer (28x28 flattened) -> Hidden Layer 1
            nn.ReLU(),           # Activation Function
            nn.Linear(256, 128), # Hidden Layer 2
            nn.ReLU(),
            nn.Linear(128, 10)   # Output Layer (10 classes for digits 0-9)
        )

    def forward(self, x):
        # Flatten the input images from (B, 1, 28, 28) to (B, 784)
        return self.model(x.view(x.size(0), -1))


# Experiment 2: Wider Architecture with an extra Hidden Layer
class MLP_Exp2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 512), # Increased number of neurons
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # Flatten the input images
        return self.model(x.view(x.size(0), -1))


# ==========================================
# 3. REUSABLE TRAIN & VALIDATION FUNCTION
# ==========================================
def train_and_evaluate(model, lr, epochs=5, tag="EXP"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss() # Loss function suitable for multi-class classification
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Dictionary to track loss and accuracy metrics per epoch
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        train_correct = 0
        train_total = 0
        running_train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # Track training metrics
            running_train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # Calculate average training loss and accuracy for the epoch
        epoch_train_loss = running_train_loss / len(train_loader)
        epoch_train_acc = 100 * train_correct / train_total

        # --- Validation / Testing Phase ---
        model.eval()
        val_correct = 0
        val_total = 0
        running_val_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                # Track validation metrics
                running_val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        # Calculate average validation loss and accuracy for the epoch
        epoch_val_loss = running_val_loss / len(test_loader)
        epoch_val_acc = 100 * val_correct / val_total

        # Append epoch metrics to history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)

        print(f"[{tag}] Epoch {epoch+1:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} - Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} - Val Acc: {epoch_val_acc:.2f}%")

    return model, history


# ==========================================
# 4. RUN EXPERIMENTS
# ==========================================
print("--- Starting Experiment 1 (Baseline) ---")
# Run Exp 1: Moderate hidden layers with standard Learning Rate (0.001)
model1, history1 = train_and_evaluate(MLP_Exp1(), lr=0.001, tag="EXP1")

print("\n--- Starting Experiment 2 (Bigger Model + Higher LR) ---")
# Run Exp 2: Larger architecture with an aggressive Learning Rate (0.01)
model2, history2 = train_and_evaluate(MLP_Exp2(), lr=0.01, tag="EXP2")


# ==========================================
# 5. VISUALIZATION FUNCTIONS
# ==========================================
def plot_metrics(history, title_suffix=""):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 4))

    # Plot Training vs. Validation Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title(f'Loss Curves {title_suffix}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot Training vs. Validation Accuracy curves
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Training Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Validation Acc')
    plt.title(f'Accuracy Curves {title_suffix}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.show()

# Display plots for Experiment 1
plot_metrics(history1, "- Experiment 1")

# Display plots for Experiment 2
plot_metrics(history2, "- Experiment 2")


# ==========================================
# 6. FINAL COMPARISON REPORT FOR README
# ==========================================
print("\n" + "="*30)
print("  FINAL RESULTS FOR REPORT/README")
print("="*30)
print(f"EXP1 -> Final Test Loss: {history1['val_loss'][-1]:.4f} | Final Test Accuracy: {history1['val_acc'][-1]:.2f}%")
print(f"EXP2 -> Final Test Loss: {history2['val_loss'][-1]:.4f} | Final Test Accuracy: {history2['val_acc'][-1]:.2f}%")
print("="*30)