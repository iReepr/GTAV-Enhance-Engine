"""Training script for the GTA V image enhancement GAN.

Trains a ResNet generator with a PatchGAN discriminator using adversarial
and perceptual losses. Supports automatic checkpoint resumption.
"""

import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import GTADataset
from models import ResnetGenerator, Discriminator
from loss import GANLoss, PerceptualLoss

# --- CONFIGURATION ---
LEGACY_PATH = "../data/legacy/images"
ENHANCED_PATH = "../data/enhanced/images"
CHECKPOINT_DIR = "../models/checkpoints"
EPOCHS = 10
BATCH_SIZE = 4
IMAGE_SIZE = 256
LR = 0.0002
LAMBDA_PERCEPTUAL = 10.0


def train():
    """Run the full training loop with crash-recovery checkpointing."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting perceptual training on: {device}")

    dataset = GTADataset(LEGACY_PATH, ENHANCED_PATH, image_size=IMAGE_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    generator = ResnetGenerator().to(device)
    discriminator = Discriminator().to(device)

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))

    criterion_GAN = GANLoss().to(device)
    criterion_perceptual = PerceptualLoss().to(device)

    scaler = torch.cuda.amp.GradScaler()

    # Crash-recovery: resume from latest checkpoint if available
    start_epoch = 0
    latest_checkpoint_path = os.path.join(CHECKPOINT_DIR, "checkpoint_latest.pth")

    if os.path.exists(latest_checkpoint_path):
        print(f"Checkpoint found! Resuming from: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)

        generator.load_state_dict(checkpoint['generator_state_dict'])
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

        start_epoch = checkpoint['epoch']
        print(f"Training will resume at epoch {start_epoch + 1}")
    else:
        print("No checkpoint found. Starting fresh training from epoch 1.")

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        loop = tqdm(dataloader, leave=True)
        loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")

        for batch in loop:
            img_legacy = batch['A'].to(device)
            img_enhanced = batch['B'].to(device)

            # --- Train Generator ---
            optimizer_G.zero_grad()
            with torch.cuda.amp.autocast():
                gen_enhanced = generator(img_legacy)

                # Adversarial loss: fool the discriminator
                pred_fake = discriminator(gen_enhanced)
                loss_G_adv = criterion_GAN(pred_fake, is_real=True)

                # Perceptual loss: preserve structural features
                loss_G_perceptual = criterion_perceptual(gen_enhanced, img_legacy)

                loss_G = loss_G_adv + (LAMBDA_PERCEPTUAL * loss_G_perceptual)

            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)

            # --- Train Discriminator ---
            optimizer_D.zero_grad()
            with torch.cuda.amp.autocast():
                pred_real = discriminator(img_enhanced)
                loss_D_real = criterion_GAN(pred_real, is_real=True)

                pred_fake_d = discriminator(gen_enhanced.detach())
                loss_D_fake = criterion_GAN(pred_fake_d, is_real=False)

                loss_D = (loss_D_real + loss_D_fake) * 0.5

            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)
            scaler.update()

            loop.set_postfix(D_loss=loss_D.item(), G_loss=loss_G.item())

        # Save latest checkpoint (overwrites previous to save space)
        checkpoint = {
            'epoch': epoch + 1,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
            'scaler_state_dict': scaler.state_dict()
        }
        torch.save(checkpoint, latest_checkpoint_path)

        # Export generator weights every 5 epochs for testing
        if (epoch + 1) % 5 == 0:
            torch.save(generator.state_dict(), os.path.join(CHECKPOINT_DIR, f"generator_epoch_{epoch+1}.pth"))
            print(f"Checkpoint for epoch {epoch+1} exported.")


if __name__ == "__main__":
    train()