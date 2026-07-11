from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_binarized_mnist(batch_size=128, threshold=0.5, data_dir="./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),  # gives values in [0, 1]
        transforms.Lambda(lambda x: (x > threshold).float()),  # binarize
        transforms.Lambda(lambda x: x.view(-1))  # flatten 28x28 -> 784
    ])

    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader