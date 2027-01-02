from pathlib import Path
import torch
import importlib
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import CNNClassifier.entity.config_entity
importlib.reload(CNNClassifier.entity.config_entity)
from CNNClassifier.entity.config_entity import TrainingConfig
from pathlib import Path

class Training:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print("CUDA Available:", torch.cuda.is_available())
        print("Device Name:", torch.cuda.get_device_name(0))


    def get_base_model(self):
        # Loads the full nn.Sequential model saved by PrepareBaseModel
        self.model = torch.load(
            self.config.updated_base_model_path,
            map_location=self.device,
            weights_only=False
        )
        self.model.to(self.device)

    def train_valid_generator(self):
        # Matches target_size=self.config.params_image_size[:-1] -> (224, 224)
        target_size = tuple(self.config.params_image_size[:-1])

        # Equivalent to Keras rescale=1./255 (ToTensor scales [0, 255] -> [0.0, 1.0])
        valid_transforms = transforms.Compose([
            transforms.Resize(
                target_size,
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor()
        ])

        if self.config.params_is_augmentation:
            train_transforms = transforms.Compose([
                transforms.Resize(
                    target_size,
                    interpolation=transforms.InterpolationMode.BILINEAR
                ),
                transforms.RandomRotation(degrees=40),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.2, 0.2),   # width_shift_range=0.2, height_shift_range=0.2
                    scale=(0.8, 1.2),       # zoom_range=0.2
                    shear=11.46             # ~0.2 radians shear_range
                ),
                transforms.ToTensor()
            ])
        else:
            train_transforms = valid_transforms

        # Create two ImageFolder instances so train & val get their own transforms cleanly
        full_train_dataset = datasets.ImageFolder(
            root=self.config.training_data,
            transform=train_transforms
        )
        full_valid_dataset = datasets.ImageFolder(
            root=self.config.training_data,
            transform=valid_transforms
        )

        # Equivalent to validation_split=0.20 (80% train, 20% validation)
        total_samples = len(full_train_dataset)
        valid_size = int(0.20 * total_samples)
        train_size = total_samples - valid_size

        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(total_samples, generator=generator).tolist()

        train_dataset = Subset(full_train_dataset, indices[:train_size])
        valid_dataset = Subset(full_valid_dataset, indices[train_size:])

        self.train_generator = DataLoader(
            train_dataset,
            batch_size=self.config.params_batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True
        )
        self.valid_generator = DataLoader(
            valid_dataset,
            batch_size=self.config.params_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True
        )

    @staticmethod
    def save_model(path: Path, model: nn.Module):
        torch.save(model, path)

    def train(self):
        # Matches your PrepareBaseModel comment: no Softmax in model because CrossEntropyLoss applies it
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.params_learning_rate
        )
        

        for epoch in range(self.config.params_epochs):
            # --- Training loop ---
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_samples = 0

            for images, labels in self.train_generator:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                train_correct += (preds == labels).sum().item()
                train_samples += labels.size(0)

            # --- Validation loop ---
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_samples = 0

            with torch.no_grad():
                for images, labels in self.valid_generator:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * images.size(0)
                    _, preds = torch.max(outputs, 1)
                    val_correct += (preds == labels).sum().item()
                    val_samples += labels.size(0)

            print(
                f"Epoch {epoch + 1}/{self.config.params_epochs} - "
                f"loss: {train_loss / train_samples:.4f} - "
                f"accuracy: {train_correct / train_samples:.4f} - "
                f"val_loss: {val_loss / val_samples:.4f} - "
                f"val_accuracy: {val_correct / val_samples:.4f}"
            )

        self.save_model(
            path=self.config.trained_model_path,
            model=self.model
        )
