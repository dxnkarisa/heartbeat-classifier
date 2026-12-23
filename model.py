import numpy as np
import torch
import torch.nn as nn

CLASSES = ["Normal", "S beat", "V beat", "F beat"]


class BeatCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()

        def block(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2),
                                 nn.BatchNorm1d(cout), nn.ReLU(), nn.MaxPool1d(2))

        self.features = nn.Sequential(block(1, 16, 7), block(16, 32, 5), block(32, 64, 3))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = BeatCNN()

    # 1. how the data changes shape through the network
    x = torch.zeros(2, 1, 180)
    print("input                :", tuple(x.shape))
    for i, blk in enumerate(model.features, 1):
        x = blk(x)
        print(f"after conv block {i}   :", tuple(x.shape))
    x = model.head[0](x)
    print("after global avg pool:", tuple(x.shape))
    print("final output         :", tuple(model(torch.zeros(2, 1, 180)).shape))

    # 2. size of the model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\ntrainable parameters :", n_params)

    # 3. sanity check: can it memorise 256 real beats (64 per class)?
    data = np.load("beats.npz")
    split = np.load("splits.npz")
    X, y = data["X"], data["y"]
    train_idx = split["patient_train"]
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(train_idx[y[train_idx] == k], 64, replace=False) for k in range(4)])
    xb = torch.from_numpy(X[pick]).unsqueeze(1)
    yb = torch.from_numpy(y[pick])

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    print("\noverfit test on 256 balanced beats:")
    for step in range(1, 301):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        if step in (1, 50, 100, 200, 300):
            model.eval()
            with torch.no_grad():
                acc = (model(xb).argmax(1) == yb).float().mean().item()
            print(f"  step {step:3d}  loss {loss.item():.3f}  accuracy {acc:.0%}")
