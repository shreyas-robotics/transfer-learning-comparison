import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# transforms
transform = transforms.Compose([
    transforms.Resize((96,96)),
    transforms.ToTensor()
])

# dataset
train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# load pretrained MobileNetV2
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# freeze feature extractor
for param in model.parameters():
    param.requires_grad = False

# replace classifier
model.classifier[1] = nn.Linear(1280, 10)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

# training loop
for epoch in range(5):

    for i, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # progress print
        if i % 100 == 0:
            print("Epoch:", epoch+1, "Batch:", i, "Loss:", loss.item())

    print("Epoch", epoch+1, "completed")

    torch.save(model.state_dict(), "transfer_model.pth")
    print("Model saved successfully")