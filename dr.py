import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import pandas as pd
import argparse

# https://www.kaggle.com/competitions/digit-recognizer

class DigitRecognizer(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(784 , hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, 10)
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits

class DigitDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file, dtype='float64')
        # Normalize features by dividing by 256
        if 'label' in self.data.columns:
            self.data.iloc[:, 1:] = self.data.iloc[:, 1:] / 256.0
        else:
            self.data = self.data / 256.0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx].to_numpy()
        if 'label' in self.data.columns:
            label = int(row[0])
            image = torch.tensor(row[1:], dtype=torch.float32)
            return image, label
        else:
            image = torch.tensor(row, dtype=torch.float32)
            return image, -1  # Dummy label for test data

def train(model, train_csv_path, epochs=2, batch_size=5, learning_rate=0.01):
    dataset = DigitDataset(train_csv_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in dataloader:
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader)}")

def eval(model, eval_csv_path):
        model.eval()
        dataset = DigitDataset(eval_csv_path)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in dataloader:
                outputs = model(images)
                predicted = torch.argmax(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                #print(f"Predicted: {predicted.item()}, True: {labels.item()}")
        print(f"Accuracy: {100 * correct / total}%")

def submit(model, test_csv_path, submission_csv_path):
    model.eval()
    dataset = DigitDataset(test_csv_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    predicted_labels = []
    with torch.no_grad():   
        for images, _ in dataloader:
            outputs = model(images)
            predicted = torch.argmax(outputs, dim=1)
            predicted_labels.append(predicted.item())
    submission_df = pd.DataFrame({
        "ImageId": range(1, len(predicted_labels) + 1),
        "Label": predicted_labels
    })
    submission_df.to_csv(submission_csv_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", type=str, choices=["train", "eval", "submit"])
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("csv_path", type=str)
    args = parser.parse_args()
    
    model = DigitRecognizer(hidden_size=args.hidden_size)

    if args.command == "train":
        train(model, args.csv_path, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
        torch.save(model.state_dict(), "models/digit_recognizer.pth")
    elif args.command == "eval":
        model.load_state_dict(torch.load("models/digit_recognizer.pth"))
        eval(model, args.csv_path)
    elif args.command == "submit":
        model.load_state_dict(torch.load("models/digit_recognizer.pth"))
        submit(model, args.csv_path, "data/submission.csv")

