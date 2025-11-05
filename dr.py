import math
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.widgets import Button
from sklearn.metrics import confusion_matrix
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
model_path = "models/digit_recognizer.pth"
report_df = None
split_ratio, eval_part = 1, 1
ignore_list = set()
sort_outliers = False

class DigitRecognizer(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        if network == "cnn":
            self.layers = torch.nn.Sequential(
                torch.nn.Unflatten(1, (1, 28, 28)),
                torch.nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),
                torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(kernel_size=2, stride=2),
                torch.nn.Flatten(),
                torch.nn.Linear(64 * 7 * 7, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 10)
            )
        elif network == "capsnet":
            # Placeholder for CapsNet architecture
            raise NotImplementedError("CapsNet architecture is not implemented yet.")
        else:
            network = [int(size) for size in args.network.split(',')]
            if len(network) == 1:
                self.layers = torch.nn.Sequential(
                    torch.nn.Linear(784 , network),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network, 10)
                )
            elif len(network) == 2:
                self.layers = torch.nn.Sequential(
                    torch.nn.Linear(784 , network[0]),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network[0], network[1]),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network[1], 10)
                )
            elif len(network) == 3:
                self.layers = torch.nn.Sequential(
                    torch.nn.Linear(784 , network[0]),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network[0], network[1]),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network[1], network[2]),
                    torch.nn.ReLU(),
                    torch.nn.Linear(network[2], 10)
                )
            else:
                raise ValueError("network must be of length 1, 2, or 3")

    def forward(self, x):
        logits = self.layers(x)
        return logits

class DigitDataset(Dataset):
    def __init__(self, csv_file, training=True, split_ratio=1, eval_part=1):
        global ignore_list, sort_outliers

        self.data = pd.read_csv(csv_file, dtype='float64')
        if split_ratio > 1:
            total_size = len(self.data)
            part_size = total_size // split_ratio
            start_idx = (eval_part - 1) * part_size
            end_idx = eval_part * part_size if eval_part < split_ratio else total_size
            if training:
                # Exclude eval_part for training
                self.data = pd.concat([
                    self.data.iloc[:start_idx],
                    self.data.iloc[end_idx:]
                ]) #.reset_index(drop=True)
                if sort_outliers:
                    self.data = self.data[~self.data.index.isin(ignore_list)]
            else:
                # Use eval_part for this split
                self.data = self.data.iloc[start_idx:end_idx] #.reset_index(drop=True)
        self.transform = transforms.Compose([
            #transforms.RandomRotation(15),
            transforms.RandomAffine(15, translate=(0.1, 0.1)),
            transforms.ToTensor()
        ])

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
    global device, model, csv_path, epochs, batch_size, learning_rate, split_ratio, eval_part
    dataset = DigitDataset(csv_path, training=True, split_ratio=split_ratio, eval_part=eval_part)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)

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
    global device, model, csv_path, report_df
    model.eval()
    dataset = DigitDataset(csv_path, training=False, split_ratio=split_ratio, eval_part=eval_part)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    report_rows = []
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted_indices = torch.topk(outputs, 10).indices[0].cpu().numpy()
            predicted_values = torch.softmax(torch.topk(outputs, 10).values[0], dim=0).cpu().numpy()
            total += 1
            if predicted_indices[0] == labels:
                correct += 1
            report_rows.append({
                "ImageIndex": dataset.data.index[total - 1],
                "TrueLabel": labels.item(),
                "Prediction1": predicted_indices[0],
                "Prediction2": predicted_indices[1],  
                "Prediction3": predicted_indices[2],
                "Top1Prob": predicted_values[0],
                "Top2Prob": predicted_values[1],
                "Top3Prob": predicted_values[2]
            })
    report_df = pd.DataFrame(report_rows)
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

def load_list_from_file(file_path):
    try:
        with open(file_path, "r") as f:
            return set(int(line.strip()) for line in f if line.strip())
    except FileNotFoundError:
        return set()
    
def save_list_to_file(lst, file_path):
    with open(file_path, "w") as f:
        for item in lst:
            f.write(f"{item}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", type=str, choices=["train", "eval", "submit"], 
                        help="Command to execute: train, eval, or submit")
    parser.add_argument("csv_path", type=str, 
                        help="Path to the CSV file for training or evaluation")
    parser.add_argument("--network", type=str, default="64",
                        help="Comma-separated sizes of hidden layers, e.g., '64' or '186,44' or just 'cnn' for convolutional network")
    parser.add_argument("--model_path", type=str, default="models/digit_recognizer.pth",
                        help="Path to save or load the model")
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default=None, 
                        help="Device to use for training. Defaults to cuda if available")
    parser.add_argument("--epochs", type=int, default=150, 
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=60, 
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.2,
                        help="Learning rate for optimizer")
    parser.add_argument("--data_augment", action="store_true", 
                        help="Enable data augmentation")
    parser.add_argument("--split", type=str, default="1:1",
                        help="Data split ratio for training and evaluation, e.g., '2:5' means split into 5 parts, use part 2 for " 
                             "evaluation and the rest for training")
    parser.add_argument("--sort_outliers", action="store_true",
                        help="Manually sort out misclassified images after evaluation")
    args = parser.parse_args()

    command = args.command
    csv_path = args.csv_path
    epochs = args.epochs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    data_augment = args.data_augment
    model_path = args.model_path
    eval_part,split_ratio = map(int, args.split.split(':'))
    sort_outliers = args.sort_outliers
    torch.manual_seed(42)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitRecognizer(network=args.network).to(device)
    # Load ignore_list from files if they exist
    ignore_list = load_list_from_file("data/ignore_list.txt")

    if command == "train":
        loss_graph = train()
        torch.save(model.state_dict(), model_path)
        # Plot loss graph
        plt.plot(*zip(*loss_graph))
        plt.yscale('log', base=10)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.savefig("models/training_loss.png")

    elif command == "eval":
        model.load_state_dict(torch.load(model_path))
        report_df = pd.DataFrame()
        eval()
        report_df.to_csv("data/eval_report.csv", index=False)

        # Plot the confusion matrix
        cm = confusion_matrix(report_df["TrueLabel"], report_df["Prediction1"], labels=range(10))
        plt.figure(figsize=(10, 10))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.colorbar()
        tick_marks = np.arange(10)
        plt.xticks(tick_marks, tick_marks)
        plt.yticks(tick_marks, tick_marks)
        # Add text annotations to each cell
        for i in range(10):
            for j in range(10):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='red' if cm[i, j] > cm.max() / 2 else 'black')
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.savefig("models/confusion_matrix.png")
        plt.close()

        # Plot distribution of true vs predicted labels for wrong cases
        wrong_cases = report_df[report_df["TrueLabel"] != report_df["Prediction1"]]
        plt.figure(figsize=(10, 6))
        plt.hist(wrong_cases["TrueLabel"], bins=np.arange(11)-0.5, alpha=0.7, label='True Labels', color='red')
        plt.hist(wrong_cases["Prediction1"], bins=np.arange(11)-0.5, alpha=0.7, label='Predicted Labels', color='blue')
        plt.xlabel("Digit")
        plt.ylabel("Count")
        plt.xticks(range(10))
        plt.title("Distribution of True vs Predicted Labels for Wrong Cases")
        plt.legend()
        plt.savefig("models/wrong_cases_distribution.png")
        plt.close()

        # Show images of all wrong cases
        wrong_cases = wrong_cases.sort_values(by=["TrueLabel", "Prediction1"])
        n_cols = math.ceil(math.sqrt(16.0/9.0*len(wrong_cases)))
        n_rows = math.ceil(len(wrong_cases) / n_cols)
        fig_width = n_cols
        fig_height = n_rows
        #print(f"Displaying {len(wrong_cases)} wrong cases in a grid of {n_rows} rows and {n_cols} columns.")
        #print(f"Figure size: {fig_width} x {fig_height}")
        plt.figure(figsize=(fig_width, fig_height))
        img_idx = 0
        csv_df = pd.read_csv(csv_path, dtype='float64')
        for index, row in wrong_cases.iterrows():
            image_index = int(row["ImageIndex"])
            image_row = csv_df.iloc[image_index]
            image = image_row[1:].to_numpy().reshape(28, 28).astype(np.uint8)
            img_idx += 1
            plt.subplot(n_rows, n_cols, img_idx)
            plt.imshow(image, cmap='gray')
            plt.axis('off')
            plt.subplots_adjust(left=0.1, right=0.95, bottom=0.03, top=0.92, hspace=0.4, wspace=0.1)
            plt.title(f"T:{int(row['TrueLabel'])}, P:{int(row['Prediction1'])}, {100.0*row['Top1Prob']:.1f}%\n{image_index}", fontsize=8)
        plt.suptitle("Wrongly Classified Images", fontsize=16)
        plt.tight_layout()
        plt.savefig("models/wrongly_classified_images.png")
        plt.close()

        # Manually sort through wrong cases
        if sort_outliers:
            for index, row in wrong_cases.iterrows():
                image_index = int(row["ImageIndex"])
                image_row = csv_df.iloc[image_index]
                image = image_row[1:].to_numpy().reshape(28, 28).astype(np.uint8)
                plt.figure()
                plt.imshow(image, cmap='gray')
                plt.axis('off')
                plt.title(f"True: {int(row['TrueLabel'])}, Predicted: {int(row['Prediction1'])} ({100.0*row['Top1Prob']:.2f}%)\nIndex: {image_index}")
                # Create axes for buttons at the bottom of the figure
                ax_ignore = plt.axes([0.1, 0.05, 0.25, 0.075])
                ax_enforce = plt.axes([0.4, 0.05, 0.25, 0.075])
                ax_next = plt.axes([0.7, 0.05, 0.25, 0.075])
                
                but_ignore = Button(ax_ignore, 'Ignore in Training')
                def ignore(event):
                    ignore_list.add(index)
                    plt.close()
                but_ignore.on_clicked(ignore)
                but_next = Button(ax_next, 'Next')
                def next(event):
                    plt.close()
                but_next.on_clicked(next)
                plt.show()
            save_list_to_file(ignore_list, "data/ignore_list.txt")

    elif command == "submit":
        model.load_state_dict(torch.load(model_path))
        submit("data/submission.csv")

