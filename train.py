"""Train TrueVision.
Data layout:  data/authentic/*.jpg   data/forged/*.jpg
Usage: python train.py --data data --epochs 15 --batch 32 --lr 1e-4
Datasets (download yourself, licensing applies): CASIA v2, Columbia Splicing,
IMD2020, FaceForensics++ (faces). No dataset/weights are bundled with this repo.
"""
import argparse, os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from src.model import build_model, CLASSES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="models/truevision.pth")
    a = ap.parse_args()
    for c in CLASSES:
        if not os.path.isdir(os.path.join(a.data, c)):
            raise SystemExit(f"Missing {a.data}/{c}/ - see README dataset layout.")
    tf_train = transforms.Compose([
        transforms.Resize((256, 256)), transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    full = datasets.ImageFolder(a.data, transform=tf_train)  # class order = alphabetical
    assert full.classes == CLASSES, f"Expected folders {CLASSES}, got {full.classes}"
    n_val = max(1, int(0.2 * len(full)))
    train_ds, val_ds = random_split(full, [len(full) - n_val, n_val],
                                     generator=torch.Generator().manual_seed(42))
    val_ds.dataset = datasets.ImageFolder(a.data, transform=tf_val)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss()
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=a.batch)
    best = 0.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
        sched.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item(); total += len(y)
        acc = correct / max(total, 1)
        print(f"epoch {epoch}/{a.epochs}  val_acc={acc:.3f}")
        if acc >= best:
            best = acc; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "val_acc": acc}, a.out)
    print(f"Best val accuracy {best:.3f} -> saved {a.out}")

if __name__ == "__main__":
    main()
