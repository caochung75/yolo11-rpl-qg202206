from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

from qg_dataset import (
    load_classes,
    QGPascalVOCDataset,
    qg_collate_fn,
)
from rpl_module import RPLNet, RPLPrototype, rpl_saliency_loss, rpl_prototype_loss


def build_dataloaders(
    img_root: Path,
    ann_root: Path,
    cls_file: Path,
    img_size: int = 640,
    batch_size: int = 8,
):
    class_names, class_to_id = load_classes(cls_file)
    num_classes = len(class_names)

    all_imgs = sorted(list(img_root.glob("*.jpg")) + list(img_root.glob("*.JPG")))
    print("Total image files:", len(all_imgs))

    random.shuffle(all_imgs)
    val_ratio = 0.2
    val_count = int(len(all_imgs) * val_ratio)
    val_imgs = all_imgs[:val_count]
    train_imgs = all_imgs[val_count:]

    print("Train images:", len(train_imgs))
    print("Val images:", len(val_imgs))

    train_dataset = QGPascalVOCDataset(train_imgs, ann_root, class_to_id, num_classes, img_size)
    val_dataset   = QGPascalVOCDataset(val_imgs,   ann_root, class_to_id, num_classes, img_size)

    class_freq = torch.from_numpy(train_dataset.class_freq.astype("float32"))
    class_freq = torch.clamp(class_freq, min=1.0)
    print("Class freq tensor:", class_freq)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=qg_collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=qg_collate_fn,
        pin_memory=True,
    )
    return (
        class_names,
        class_freq,
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    )


def train_one_epoch(
    epoch,
    model_det,
    rpl_net,
    rpl_proto,
    det_criterion,
    loader,
    optimizer,
    class_freq,
    device,
    lambda_sal=1.0,
    lambda_proto=0.1,
):
    model_det.train()
    rpl_net.train()
    rpl_proto.train()

    running_det = 0.0
    running_sal = 0.0
    running_proto = 0.0
    running_total = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for batch in pbar:
        imgs = batch["img"].to(device)
        bboxes = batch["bboxes"].to(device)
        cls = batch["cls"].to(device)
        batch_idx = batch["batch_idx"].to(device)

        batch_yolo = {
            "img": imgs,
            "bboxes": bboxes,
            "cls": cls,
            "batch_idx": batch_idx,
        }

        preds = model_det(imgs)
        det_loss, _ = det_criterion(preds, batch_yolo)

        # RPL part – NOTE: đoạn tạo gt_sal_mask & feat_per_box bạn copy từ notebook vào đây
        feat, sal = rpl_net(imgs)  # (B,C,h,w), (B,1,h,w)
        # TODO: sử dụng bboxes, cls để tạo gt_sal_mask và feat_per_box giống notebook
        sal_loss = torch.tensor(0.0, device=device)
        proto_loss = torch.tensor(0.0, device=device)

        total_loss = det_loss + lambda_sal * sal_loss + lambda_proto * proto_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        running_det += det_loss.item()
        running_sal += sal_loss.item()
        running_proto += proto_loss.item()
        running_total += total_loss.item()

        n = pbar.n + 1
        pbar.set_postfix(
            det=f"{running_det/n:.4f}",
            sal=f"{running_sal/n:.4f}",
            proto=f"{running_proto/n:.4f}",
            total=f"{running_total/n:.4f}",
        )

    n = len(loader)
    return (
        running_det / n,
        running_sal / n,
        running_proto / n,
        running_total / n,
    )


@torch.no_grad()
def eval_one_epoch(
    epoch,
    model_det,
    rpl_net,
    rpl_proto,
    det_criterion,
    loader,
    class_freq,
    device,
    lambda_sal=1.0,
    lambda_proto=0.1,
):
    model_det.eval()
    rpl_net.eval()
    rpl_proto.eval()

    running_det = 0.0
    running_sal = 0.0
    running_proto = 0.0
    running_total = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [val]", leave=False)
    for batch in pbar:
        imgs = batch["img"].to(device)
        bboxes = batch["bboxes"].to(device)
        cls = batch["cls"].to(device)
        batch_idx = batch["batch_idx"].to(device)

        batch_yolo = {
            "img": imgs,
            "bboxes": bboxes,
            "cls": cls,
            "batch_idx": batch_idx,
        }

        preds = model_det(imgs)
        det_loss, _ = det_criterion(preds, batch_yolo)

        feat, sal = rpl_net(imgs)
        # TODO: giống train_one_epoch – copy đoạn tạo gt_sal_mask, feat_per_box, labels_box từ notebook
        sal_loss = torch.tensor(0.0, device=device)
        proto_loss = torch.tensor(0.0, device=device)

        total_loss = det_loss + lambda_sal * sal_loss + lambda_proto * proto_loss

        running_det += det_loss.item()
        running_sal += sal_loss.item()
        running_proto += proto_loss.item()
        running_total += total_loss.item()

        n = pbar.n + 1
        pbar.set_postfix(
            det=f"{running_det/n:.4f}",
            sal=f"{running_sal/n:.4f}",
            proto=f"{running_proto/n:.4f}",
            total=f"{running_total/n:.4f}",
        )

    n = len(loader)
    return (
        running_det / n,
        running_sal / n,
        running_proto / n,
        running_total / n,
    )


def main():
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    img_root = Path("data/qg202206/labeled_data/image")
    ann_root = Path("data/qg202206/labeled_data/anotation")
    cls_file = Path("data/qg202206/labeled_data/predefined_classes.txt")

    (
        class_names,
        class_freq,
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    ) = build_dataloaders(img_root, ann_root, cls_file, img_size=640, batch_size=8)

    # Load YOLO11s pretrained
    yolo = YOLO("yolo11s.pt")
    model_det = yolo.model.to(device)
    model_det.train()

    det_criterion = v8DetectionLoss(model_det)
    if isinstance(det_criterion.hyp, dict):
        det_criterion.hyp = SimpleNamespace(**det_criterion.hyp)
        for k, v in dict(box=7.5, cls=0.5, dfl=1.5).items():
            if not hasattr(det_criterion.hyp, k):
                setattr(det_criterion.hyp, k, v)

    # RPL modules
    rpl_net = RPLNet(in_channels=3, feat_channels=64).to(device)
    rpl_proto = RPLPrototype(num_classes=len(class_names), feat_dim=64).to(device)

    params = list(model_det.parameters()) + list(rpl_net.parameters()) + list(rpl_proto.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)

    out_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_det_path = out_dir / "best_det_qg11s_rpl.pth"
    best_rpl_path = out_dir / "best_rpl_qg11s.pth"

    NUM_EPOCHS = 25
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        det_tr, sal_tr, proto_tr, tot_tr = train_one_epoch(
            epoch,
            model_det,
            rpl_net,
            rpl_proto,
            det_criterion,
            train_loader,
            optimizer,
            class_freq.to(device),
            device,
            lambda_sal=1.0,
            lambda_proto=0.1,
        )

        det_val, sal_val, proto_val, tot_val = eval_one_epoch(
            epoch,
            model_det,
            rpl_net,
            rpl_proto,
            det_criterion,
            val_loader,
            class_freq.to(device),
            device,
            lambda_sal=1.0,
            lambda_proto=0.1,
        )

        scheduler.step()

        print(
            f"Epoch {epoch:02d}: train_total={tot_tr:.4f}, val_total={tot_val:.4f}, "
            f"(det_tr={det_tr:.4f}, sal_tr={sal_tr:.4f}, proto_tr={proto_tr:.4f})"
        )

        history.append(
            {
                "epoch": epoch,
                "det_tr": det_tr,
                "sal_tr": sal_tr,
                "proto_tr": proto_tr,
                "tot_tr": tot_tr,
                "det_val": det_val,
                "sal_val": sal_val,
                "proto_val": proto_val,
                "tot_val": tot_val,
            }
        )

        if tot_val < best_val_loss:
            best_val_loss = tot_val
            torch.save(model_det.state_dict(), best_det_path)
            torch.save(
                {
                    "rpl_net": rpl_net.state_dict(),
                    "rpl_proto": rpl_proto.state_dict(),
                },
                best_rpl_path,
            )
            print(f"  >> Saved new best weights to {best_det_path}")

    import pandas as pd
    df_hist = pd.DataFrame(history)
    df_hist.to_csv(out_dir / "history_yolo11s_rpl.csv", index=False)


if __name__ == "__main__":
    main()
