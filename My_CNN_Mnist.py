import torch
import numpy as np
import scipy.io as sio
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from multiprocessing import freeze_support
class Mydataset(Dataset):

    def __init__(self, train):
        data = sio.loadmat('mnist.mat')

        if train:
            self.X = data['train_images']
            self.Y = data['train_labels']

        else:
            self.X = data['test_images']
            self.Y = data['test_labels']

        self.X = torch.tensor(self.X, dtype=torch.float32).unsqueeze(0)
        self.X = self.X.permute(3, 0, 1, 2)
        self.X = self.X / 255.0
        self.Y = torch.tensor(self.Y, dtype=torch.long).squeeze()
        self.len = len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.Y[index]

    def __len__(self):
        return self.len


Train_data = Mydataset(True)
Test_data = Mydataset(False)


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
)

Train_data = Mydataset(...)
Test_data = Mydataset(...)

train_loader = DataLoader(
        Train_data,
        batch_size=256,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )

test_loader = DataLoader(
        Test_data,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
model = CNN().to(device)


print("当前设备：", device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        predicted = torch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy_train = correct / total

    print(
        f'Epoch [{epoch + 1}/{epochs}], '
        f'Loss: {total_loss / len(train_loader):.4f}, '
        f'Accuracy_train: {accuracy_train * 100:.2f}%'
    )


#test
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        predicted = torch.argmax(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    accuracy_test = correct / total
    print(
        f'Accuracy_test: {accuracy_test * 100:.2f}%'
   )