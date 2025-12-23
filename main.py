import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import net
import ksigma
from torch.cuda.amp import autocast, GradScaler

IF_WANDB = 1
PRE_LOAD_PTH = None#"denoise_epoch_10.pth"
LEARNING_RATE = 0.002
NUM_EPOCHS = 100000

def train():
    device = torch.device("cuda")

    # 结果目录
    os.makedirs("results", exist_ok=True)

    # 初始化 WandB
    if IF_WANDB:
        import wandb
        os.environ["WANDB_API_KEY"] = "72217df9e0f4d28c36a5727db964576fb2caac26"
        wandb.init(project="n2n-project-new", name="add noise_nikon_adamW_52")

    dataset = ksigma.RawDenoisingDataset()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=8, pin_memory=True)

    # 模型
    model = net.Network().to(device)
    if PRE_LOAD_PTH:
        checkpoint = torch.load(PRE_LOAD_PTH, map_location=device)
        model.load_state_dict(checkpoint, strict=True)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.99) ,amsgrad=False)
    scaler = GradScaler()

    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        
        for batch_idx, (inputs, targets, params) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = torch.abs(outputs - targets)
                loss_ref = torch.mean(torch.abs(inputs - targets), dim=(1, 2, 3))
                loss = loss / (loss_ref[:, None, None, None] + loss_ref.mean() / 100) #防止除0
                loss = loss.mean()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch}/{NUM_EPOCHS}] Step [{batch_idx}] RMS Loss: {loss.item():.6f}")


        # 打印损失函数
        avg_loss = epoch_loss / len(dataloader)
        print(f"=== Epoch {epoch} Done. Avg Loss: {avg_loss:.6f} ===")

        # 记录到 WandB
        if IF_WANDB:
            wandb.log({"epoch": epoch, "avg_loss": avg_loss})
        if epoch % 10 == 0:
            # 存图
            n_t = inputs[0].detach().cpu()
            p_t = outputs[0].detach().cpu()
            c_t = targets[0].detach().cpu()
            par_t = params[0].detach().cpu()
            save_name = f"results/epoch_{epoch}.png"
            ksigma.save_visual_comparison(n_t, p_t, c_t, par_t, save_name)
            # 保存模型
            torch.save(model.state_dict(), f"results/denoise_epoch_{epoch}.pth")


if __name__ == "__main__":
    train()