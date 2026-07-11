import torch

from ddlgn.model import DDLGN
from ddlgn.data import get_binarized_mnist
from ddlgn.trainer import train, evaluate
from ddlgn.hard_ddlgn import to_hard_network
from ddlgn.aggregation import classify_aggregate

train_loader, test_loader = get_binarized_mnist(batch_size=100)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = DDLGN(n_layers=6, n_neurons=8000, input_size=784)

model = train(model, train_loader, test_loader,
              k_classes=10, tau=10.0, n_epochs=10, lr=0.01,
              device=device)

# after training, check the discretization gap:
soft_test_acc = evaluate(model, test_loader, k_classes=10, tau=10.0,
                          device=device)
print(f"Soft (pre-discretization) test acc: {soft_test_acc:.4f}")

hard_layers = to_hard_network(model)
hard_layers = hard_layers.to(device)

def hard_forward(hard_layers, z):
    for layer in hard_layers:
        z = layer(z)
    return z

# evaluate the hard network manually 
device = device
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        z = hard_forward(hard_layers, images)
        logits = classify_aggregate(z, k_classes=10, tau=10.0)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += images.size(0)

print(f"Hard (post-discretization) test acc: {correct/total:.4f}")