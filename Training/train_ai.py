import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


class GestureDataset(Dataset):
    # Adapt the NumPy landmark arrays to the format expected by PyTorch.

    def __init__(self, features, labels):
        # Features become floating-point tensors for the neural network;
        # labels are integer class IDs required by CrossEntropyLoss.
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 2. Lightweight Multi-Layer Perceptron (Sub-millisecond inference)
class GestureClassifier(nn.Module):
    # Small fully connected network for classifying one hand gesture.
    # The final layer returns one raw score (logit) for each gesture class.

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
        # Return one score per gesture class.
        return self.net(x)


def train_model():
    # Load the landmark CSV, train the classifier, evaluate it, and save it.
    csv_file = 'DataSet/gesture_dataset.csv'
    df = pd.read_csv(csv_file)

    # Each hand has 21 landmarks with three coordinates each: 21 * 3 = 63.
    X = df.iloc[:, 1:].values
    y = df.iloc[:, 0].values

    # Keep 80% for learning and 20% for validation. Stratification keeps
    # each gesture represented in both subsets in roughly the same ratio.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(GestureDataset(X_val, y_val), batch_size=32, shuffle=False)

   
    model = GestureClassifier(input_dim=63, num_classes=7)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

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

    # Compare predictions with samples the model never trained on. This gives
    # a more honest estimate of how it will perform with a live hand.
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            outputs = model(batch_x)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.numpy())
            all_targets.extend(batch_y.numpy())
    print("\n--- Validation Performance ---")
    print(classification_report(all_targets, all_preds))
    print("Confusion Matrix:\n", confusion_matrix(all_targets, all_preds))

    # Save only the learned weights; the model architecture is rebuilt when
    # the prediction script loads them.
    torch.save(model.state_dict(), 'gesture_classifier.pth')
    print("Model saved to 'gesture_classifier.pth'")

if __name__ == "__main__":
    train_model()