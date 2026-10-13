import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 1. Custom Dataset Loader
class GestureDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 2. Lightweight Multi-Layer Perceptron (Sub-millisecond inference)
class GestureClassifier(nn.Module):
    def __init__(self, input_dim=63, num_classes=7):
        super(GestureClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

def train_model():
    csv_file = 'DataSet/gesture_dataset.csv'
    df = pd.read_csv(csv_file)

    X = df.iloc[:, 1:].values  # 63 landmark coordinates
    y = df.iloc[:, 0].values   # Class label (0, 1, 2, 3)

    # Train/Val Split (Stratified to maintain class ratios)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(GestureDataset(X_val, y_val), batch_size=32, shuffle=False)

    num_classes = len(np.unique(y))
    model = GestureClassifier(input_dim=63, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    """
    best_val_loss = float("inf")
    patience = 10
    epochs_without_improvement = 0

    for epoch in range(100):
        model.train()

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                validation_loss += criterion(outputs, batch_y).item()

        validation_loss /= len(val_loader)

        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "gesture_classifier_best.pth")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping")
            break
    """
    # Training Loop
    epochs = 100
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(train_loader):.4f}")

    # Validation & Metrics
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            outputs = model(batch_x)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.numpy())
            all_targets.extend(batch_y.numpy())
    """"""
    print("\n--- Validation Performance ---")
    print(classification_report(all_targets, all_preds))
    print("Confusion Matrix:\n", confusion_matrix(all_targets, all_preds))

    # Save weights
    torch.save(model.state_dict(), 'gesture_classifier.pth')
    print("Model saved to 'gesture_classifier.pth'")

if __name__ == "__main__":
    train_model()