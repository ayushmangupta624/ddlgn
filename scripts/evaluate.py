import argparse
import torch

from ddlgn.model import DDLGN
from ddlgn.data import get_binarized_mnist
from ddlgn.trainer import evaluate
from ddlgn.hard_ddlgn import to_hard_network
from ddlgn.aggregation import classify_aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_neurons", type=int, default=8000)
    parser.add_argument("--input_size", type=int, default=784)
    parser.add_argument("--k_classes", type=int, default=10)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, test_loader = get_binarized_mnist(batch_size=args.batch_size)

    model = DDLGN(n_layers=args.n_layers, n_neurons=args.n_neurons, input_size=args.input_size)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device)

    soft_test_acc = evaluate(model, test_loader, args.k_classes, args.tau, device)
    print(f"Soft (pre-discretization) test acc: {soft_test_acc:.4f}")

    hard_layers = to_hard_network(model).to(device)

    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            z = images
            for layer in hard_layers:
                z = layer(z)
            logits = classify_aggregate(z, args.k_classes, args.tau)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += images.size(0)

    print(f"Hard (post-discretization) test acc: {correct / total:.4f}")


if __name__ == "__main__":
    main()