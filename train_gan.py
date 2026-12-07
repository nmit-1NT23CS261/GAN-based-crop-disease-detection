import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils

# ================= SETTINGS =================

# CHANGE THIS ONLY FOR EACH DISEASE
DISEASE_NAME = "tomato_Bacterial_spot"

# Examples:
# "tomato_Late_blight"
# "tomato_Leaf_Mold"
# "tomato_Bacterial_spot"

SAVE_NAME = DISEASE_NAME.lower() + "_gan.pt"

dataroot = "dataset"

image_size = 128
batch_size = 64

# 🔥 Improved GAN settings
nz = 256
ngf = 128
ndf = 128

num_epochs = 170
lr = 0.0001
beta1 = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)
print("Training GAN for:", DISEASE_NAME)

# ================= DATASET =================

dataset = dset.ImageFolder(
    root=dataroot,
    transform=transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])
)

# ================= FILTER SELECTED DISEASE =================

dataset.samples = [
    s for s in dataset.samples
    if DISEASE_NAME in s[0]
]

dataset.targets = [0] * len(dataset.samples)

print("Total Images:", len(dataset))

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

# ================= WEIGHT INIT =================

def weights_init(m):
    classname = m.__class__.__name__

    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# ================= GENERATOR =================

class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(

            # 1x1 → 4x4
            nn.ConvTranspose2d(nz, ngf * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 16),
            nn.ReLU(True),

            # 4 → 8
            nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            # 8 → 16
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # 16 → 32
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # 32 → 64
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # 64 → 128
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)

# ================= DISCRIMINATOR =================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(

            # 128 → 64
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 → 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 → 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 → 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 → 4
            nn.Conv2d(ndf * 8, ndf * 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 16),
            nn.LeakyReLU(0.2, inplace=True),

            # 4 → 1
            nn.Conv2d(ndf * 16, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)

# ================= INITIALIZE =================

netG = Generator().to(device)
netD = Discriminator().to(device)

netG.apply(weights_init)
netD.apply(weights_init)

criterion = nn.BCELoss()

optimizerD = optim.Adam(
    netD.parameters(),
    lr=lr,
    betas=(beta1, 0.999)
)

optimizerG = optim.Adam(
    netG.parameters(),
    lr=lr,
    betas=(beta1, 0.999)
)

fixed_noise = torch.randn(16, nz, 1, 1, device=device)

# ================= OUTPUT FOLDER =================

output_folder = f"outputs/{DISEASE_NAME}"
os.makedirs(output_folder, exist_ok=True)

# ================= TRAINING =================

print("Starting GAN Training...")

for epoch in range(num_epochs):

    for i, data in enumerate(dataloader, 0):

        # ================= TRAIN D =================

        netD.zero_grad()

        real = data[0].to(device)

        b_size = real.size(0)

        label = torch.full(
            (b_size,),
            1.,
            dtype=torch.float,
            device=device
        )

        output = netD(real).view(-1)

        errD_real = criterion(output, label)

        errD_real.backward()

        noise = torch.randn(
            b_size,
            nz,
            1,
            1,
            device=device
        )

        fake = netG(noise)

        label.fill_(0.)

        output = netD(fake.detach()).view(-1)

        errD_fake = criterion(output, label)

        errD_fake.backward()

        optimizerD.step()

        # ================= TRAIN G =================

        netG.zero_grad()

        label.fill_(1.)

        output = netD(fake).view(-1)

        errG = criterion(output, label)

        errG.backward()

        optimizerG.step()

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss_D: {(errD_real + errD_fake).item():.4f} "
        f"Loss_G: {errG.item():.4f}"
    )

    # ================= SAVE SAMPLE IMAGES =================

    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu()

    vutils.save_image(
        fake,
        f"{output_folder}/epoch_{epoch+1}.png",
        normalize=True,
        nrow=4
    )

# ================= SAVE MODEL =================

os.makedirs("model", exist_ok=True)

torch.save(
    netG.state_dict(),
    f"model/{SAVE_NAME}"
)

print("GAN Training Complete!")
print("Saved Model:", SAVE_NAME)