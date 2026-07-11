import torch
import torch.nn.functional as F
from ddlgn.aggregation import classify_aggregate

def train(model, train_loader, test_loader, k_classes=10, tau=10.0,
          n_epochs=10, lr=0.01, device="cuda"):

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            z = model(images)                                   # [batch, n_output_neurons]
            logits = classify_aggregate(z, k_classes, tau)       # [batch, k_classes]
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        test_acc = evaluate(model, test_loader, k_classes, tau, device)

        print(f"Epoch {epoch+1}/{n_epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"test_acc={test_acc:.4f}")
        
        torch.save(model.state_dict(), f"checkpoint_epoch{epoch+1}.pt")

    return model


def evaluate(model, loader, k_classes, tau, device="cuda"):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            z = model(images)
            logits = classify_aggregate(z, k_classes, tau)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)
    return correct / total