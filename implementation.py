import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Dummy dataset for time series QA
class TimeSeriesQADataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=50, num_features=3):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_features = num_features
        self.data, self.questions, self.answers = self._generate_data()

    def _generate_data(self):
        data = np.random.rand(self.num_samples, self.seq_len, self.num_features)
        questions = []
        answers = []
        for i in range(self.num_samples):
            # Generate a random question type
            question_type = np.random.choice(["max", "min", "mean"])
            feature_idx = np.random.randint(0, self.num_features)
            if question_type == "max":
                questions.append(f"What is the maximum value of feature {feature_idx}?")
                answers.append(data[i, :, feature_idx].max())
            elif question_type == "min":
                questions.append(f"What is the minimum value of feature {feature_idx}?")
                answers.append(data[i, :, feature_idx].min())
            elif question_type == "mean":
                questions.append(f"What is the mean value of feature {feature_idx}?")
                answers.append(data[i, :, feature_idx].mean())
        return torch.tensor(data, dtype=torch.float32), questions, torch.tensor(answers, dtype=torch.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.questions[idx], self.answers[idx]

# Simple model for Time Series QA
class TimeSeriesQAModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(TimeSeriesQAModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        out = self.fc(hidden[-1])
        return out.squeeze()

# Training function
def train_model(model, dataloader, criterion, optimizer, num_epochs=10):
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for data, _, target in dataloader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(dataloader)}")

# Evaluation function
def evaluate_model(model, dataloader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data, _, target in dataloader:
            output = model(data)
            loss = ((output - target) ** 2).mean().item()
            total_loss += loss
    print(f"Evaluation Loss: {total_loss / len(dataloader)}")

if __name__ == '__main__':
    # Hyperparameters
    num_samples = 1000
    seq_len = 50
    num_features = 3
    hidden_dim = 32
    batch_size = 32
    num_epochs = 5
    learning_rate = 0.001

    # Dataset and DataLoader
    dataset = TimeSeriesQADataset(num_samples=num_samples, seq_len=seq_len, num_features=num_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model, Loss, Optimizer
    model = TimeSeriesQAModel(input_dim=num_features, hidden_dim=hidden_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Train and evaluate
    train_model(model, dataloader, criterion, optimizer, num_epochs=num_epochs)
    evaluate_model(model, dataloader)