import torch
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms

# CIFAR-10 per-channel mean and std
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')


def get_transforms():
    # Training pipeline.
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        transforms.RandomErasing(),
    ])

    # Test pipeline.
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return train_transform, test_transform


def get_cifar10(batch_size=128, num_workers=2, data_dir='./data'):
    train_transform, test_transform = get_transforms()

    train_data = torchvision.datasets.CIFAR10(data_dir, train=True, transform=train_transform, download=True)
    test_data = torchvision.datasets.CIFAR10(data_dir, train=False, transform=test_transform, download=True)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def get_calibration_loader(num_images=2000, batch_size=128, num_workers=2, data_dir='./data', seed=42):
    # Random subset of training set
    _, test_transform = get_transforms()
    train_data = torchvision.datasets.CIFAR10(data_dir, train=True, transform=test_transform, download=True)

    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_data), generator=g)[:num_images].tolist()
    calib_data = Subset(train_data, indices)

    return DataLoader(calib_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)