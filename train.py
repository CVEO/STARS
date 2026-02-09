import argparse
from src import get_test_dataloader, get_train_dataloader
import local_constant as lc
import torch
import accelerate
from src.metric import SegmentationMetric
from  src.starsv2 import STARS
import torch.nn.functional as F
import torch.optim as optim
import os
import logging
import datetime
import warnings
warnings.filterwarnings("ignore")


def setup(args):
    if args.dataset == "potsdam":
        data_root = lc.POTSDAM_ROOT
        num_classes = lc.POTSDAM_CLASS_COUNT
        data_name = lc.POTSDAM_NAME
    elif args.dataset == "vaihingen":
        data_root = lc.VAIHINGEN_ROOT
        num_classes = lc.VAIHINGEN_CLASS_COUNT
        data_name = lc.VAIHINGEN_NAME
    elif args.dataset == "whuoptsar":
        data_root = lc.WHUOPTSAR_ROOT
        num_classes = lc.WHUOPTSAR_CLASS_COUNT
        data_name = lc.WHUOPTSAR_NAME
    else:
        raise NotImplementedError()

    train_loader = get_train_dataloader(data_root, args.batch_size, data_name, args.img_size)
    test_loader = get_test_dataloader(data_root, args.batch_size, data_name, args.img_size)

    # ===================== model =========================
    model = STARS(num_classes, 1, 3)

    hidden_weights = [
        p for p in model.parameters() if (p.requires_grad)
    ]
    # hidden_gains_biases = [
    #     p for p in model.parameters() if (p.ndim < 2 and p.requires_grad)
    # ]
    # nonhidden_params = [*model.parameters(), *model.embed.parameters()]
    # param_groups = [
    #     dict(params=hidden_weights, use_muon=True, lr=args.lr, weight_decay=0.01),
    #     dict(
    #         params=hidden_gains_biases,
    #         use_muon=False,
    #         lr=args.lr,
    #         betas=(0.9, 0.95),
    #         weight_decay=0.01,
    #     ),
    # ]
    optimizer = optim.AdamW(hidden_weights, lr=args.lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.grad_accumulate_steps,
    
    )
    metric = SegmentationMetric(
        num_classes,
        ignore_index=255,
        id2label=train_loader.dataset.ID2LABEL,
        label2id=train_loader.dataset.LABEL2ID,
    )
    model, train_loader, test_loader, optimizer, lr_scheduler = (
        accelerator.prepare(
            model, train_loader, test_loader, optimizer, lr_scheduler
        )
    )

    return (
        model,
        metric,
        train_loader,
        test_loader,
        optimizer,
        lr_scheduler,
        accelerator,
    )


def train(
    model,
    metric: SegmentationMetric,
    train_loader,
    test_loader,
    optimizer,
    lr_scheduler,
    accelerator: accelerate.Accelerator,
    args,
):
    work_dir = os.path.join(args.save_dir, f"{args.dataset}_{args.model}_{args.sam_arch}")
    if accelerator.is_main_process:
        os.makedirs(work_dir, exist_ok=True)
        logger = logging.getLogger("Train Tools")
        logger.setLevel(logging.INFO)
        logger.addHandler(
            logging.FileHandler(
                os.path.join(
                    work_dir,
                    f"log-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt",
                )
            )
        )
        logger.addHandler(logging.StreamHandler())
        logger.info(args)
        logger.info(f"work_dir: {work_dir}")
    start_epoch = 0
    best_acc = 0
    log_interval = args.log_interval
    save_interval = args.save_interval
    if args.resume:
        last_state_dir = os.path.join(work_dir, "last_state")
        accelerator.load_state(last_state_dir)
        with open(os.path.join(work_dir, "last_epoch.txt"), "r") as f:
            start_epoch = int(f.readline())
            best_acc = float(f.readline())
        if accelerator.is_main_process:
            logger.info(
                f"resume from {last_state_dir}, start_epoch: {start_epoch}, best_acc: {best_acc}"
            )
    model.train()
    metric.to(accelerator.device)
    for epoch in range(start_epoch, args.num_epochs):
        total_loss = torch.zeros(1).to(accelerator.device)
        
        metric.reset()
        for i, (img, mask, depth) in enumerate(train_loader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                
                result = model(depth, img , mask)
                pred = result['sar_logits']
                metric.update(pred, mask)
                loss = result['loss']
                total_loss = total_loss + loss.detach()
                accelerator.backward(loss)
                optimizer.step()
                if (i % log_interval == 0) and accelerator.is_main_process:
                    logger.info(
                        f"Train Epoch {epoch} step {i} loss {loss.item()}"
                    )
                    logger.info(metric.to_dict("Train Step "))
        lr_scheduler.step()
        metric.sync()
        accelerator.reduce(total_loss)
        total_loss = total_loss / len(train_loader) / accelerator.num_processes
        if accelerator.is_main_process:
            logger.info(metric.to_dict(f"Train Epoch {epoch}: "))
            logger.info(f"Epoch {epoch} Train loss {total_loss.item()} ")

        metric.reset()
        total_loss.zero_()
        with torch.no_grad():
            for i, (img, mask, depth) in enumerate(test_loader):
                
                result = model(depth, img, mask)
                loss = result['loss']
                pred = result['sar_logits']
                metric.update(pred, mask)
                if torch.isnan(loss):
                    loss = torch.tensor(0.0).to(accelerator.device)
                total_loss += loss.detach()
                if (i % log_interval == 0) and accelerator.is_main_process:
                    logger.info(f"Epoch {epoch} step {i} loss {loss.item()}")
                    logger.info(metric.to_dict("Test Step"))
        metric.sync()
        accelerator.reduce(total_loss)
        total_loss = total_loss / len(test_loader) / accelerator.num_processes
        if accelerator.is_main_process:
            metric_str = metric.to_dict(f"Test Epoch {epoch}: ")
            logger.info(metric_str)
            logger.info(f"Epoch {epoch} Test loss {total_loss.item()} ")

            if metric.miou > best_acc:
                best_acc = metric.miou
                accelerator.save_state(os.path.join(work_dir, "best_state"))
                with open(os.path.join(work_dir, "best_state", "metrics.txt"), "w") as f:
                    f.write(f"{epoch}\n{best_acc}\n")
                    f.write(metric_str)
                    
                with open(os.path.join(work_dir, "best_epoch.txt"), "w") as f:
                    f.write(f"{epoch}\n{best_acc}")
            accelerator.save_state(os.path.join(work_dir, "last_state"))
            with open(os.path.join(work_dir, "last_epoch.txt"), "w") as f:
                f.write(f"{epoch}\n{best_acc}")
                
            logger.info(f"Epoch {epoch} Best Acc {best_acc}")

            if (epoch % save_interval == 0):
                accelerator.save_state(os.path.join(work_dir, f"epoch_{epoch}"))
                logger.info(f"Epoch {epoch} Model saved")
                with open(os.path.join(work_dir, f"epoch_{epoch}", "metrics.txt"), "w") as f:
                    f.write(f"{epoch}\n{best_acc}\n")
                    f.write(metric_str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_size', type=int, default=480)

    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accumulate_steps", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--save_dir", type=str, default="work_dir")
    parser.add_argument("--dataset", type=str, default="potsdam")
    parser.add_argument("--decoder_channel", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_interval", type=int, default=5)
    parser.add_argument("--log_interval", type=int, default=100)
    args = parser.parse_args()

    args, _ = parser.parse_known_args()

    model, metric, train_loader, test_loader, optimizer, lr_scheduler, accelerator = (
        setup(args)
    )

    train(
        model,
        metric,
        train_loader,
        test_loader,
        optimizer,
        lr_scheduler,
        accelerator,
        args,
    )


if __name__ == "__main__":
    main()
