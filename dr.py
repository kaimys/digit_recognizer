import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import argparse

# https://www.kaggle.com/competitions/digit-recognizer

command = None
device = None
model = None
csv_path = None
epochs = None
batch_size = None
learning_rate = None
data_augment = True

class DigitRecognizer(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        if len(hidden_size) == 1:
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(784 , hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size, 10)
            )
        elif len(hidden_size) == 2:
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(784 , hidden_size[0]),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size[0], hidden_size[1]),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size[1], 10)
            )
        elif len(hidden_size) == 3:
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(784 , hidden_size[0]),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size[0], hidden_size[1]),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size[1], hidden_size[2]),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size[2], 10)
            )
        else:
            raise ValueError("hidden_size must be of length 1, 2, or 3")

    def forward(self, x):
        logits = self.layers(x)
        return logits

class DigitDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file, dtype='float64')
        self.transform = transforms.Compose([
            transforms.RandomRotation(15),
            transforms.ToTensor()
        ])
        # Normalize features by dividing by 256
        #if 'label' in self.data.columns:
        #    self.data.iloc[:, 1:] = self.data.iloc[:, 1:] / 256.0
        #else:
            #self.data = self.data / 256.0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx].to_numpy()
        if 'label' in self.data.columns:
            label = int(row[0])
            image = row[1:]
        else:
            label = -1  # Dummy label for test data
            image = row
        if command == "train" and data_augment:
            image = image.reshape(28, 28).astype(np.uint8)
            image = transforms.ToPILImage()(image)
            image = self.transform(image)
            image = image[0].numpy().reshape(-1, 28*28)[0]
        else:
            image = image / 256.0
        image = torch.tensor(image, dtype=torch.float32)
        return image, label

def train():
    global device, model, csv_path, epochs, batch_size, learning_rate
    dataset = DigitDataset(csv_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_graph = []

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            #print(f"Batch {batch+1}/{len(dataloader)}, Loss: {loss.item()}", end='\r')
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(dataloader)}")
        loss_graph.append([epoch+1, total_loss / len(dataloader)])
    return loss_graph

def eval():
    global device, model, csv_path
    model.eval()
    dataset = DigitDataset(csv_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            #print(f"Predicted: {predicted.item()}, True: {labels.item()}")
    print(f"Accuracy: {100 * correct / total}%")

def submit(submission_csv_path):
    global device, model, csv_path
    model.eval()
    dataset = DigitDataset(csv_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    predicted_labels = []
    with torch.no_grad():   
        for images, _ in dataloader:
            images = images.to(device)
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
    parser.add_argument("--hidden_size", type=str, default="64")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--data_augment", action="store_true")
    parser.add_argument("--device", type=str)
    parser.add_argument("csv_path", type=str)
    args = parser.parse_args()

    command = args.command
    csv_path = args.csv_path
    hidden_size = [int(size) for size in args.hidden_size.split(',')]
    epochs = args.epochs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    data_augment = args.data_augment
    torch.manual_seed(42)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitRecognizer(hidden_size=hidden_size).to(device)

    if command == "train":
        loss_graph = train()
        torch.save(model.state_dict(), "models/digit_recognizer.pth")
        # Plot loss graph
        plt.plot(*zip(*loss_graph))
        plt.yscale('log', base=10)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.savefig("models/loss_graph.png")
    elif command == "eval":
        model.load_state_dict(torch.load("models/digit_recognizer.pth"))
        eval()
    elif command == "submit":
        model.load_state_dict(torch.load("models/digit_recognizer.pth"))
        submit("data/submission.csv")

