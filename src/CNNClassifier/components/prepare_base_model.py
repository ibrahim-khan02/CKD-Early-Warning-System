import os
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
from CNNClassifier.entity.config_entity import PrepareBaseModelConfig



class PrepareBaseModel:
    def __init__(self, config: PrepareBaseModelConfig):
        self.config = config

    def get_base_model(self):
        # Load VGG16 with ImageNet weights if specified
        weights = models.VGG16_Weights.DEFAULT if self.config.params_weights == "imagenet" else None
        self.model = models.vgg16(weights=weights)

        # Equivalent to include_top=False (keeps only convolutional feature extractor + pooling)
        if not self.config.params_include_top:
            self.model = nn.Sequential(
                self.model.features,
                self.model.avgpool
            )

        self.save_model(path=self.config.base_model_path, model=self.model)

    @staticmethod

    
    def _prepare_full_model(model: nn.Module, classes: int, freeze_all: bool, freeze_till: int, image_size: list):
        # 1. Freeze layers (PyTorch uses requires_grad = False instead of trainable = False)
        if freeze_all:
            for param in model.parameters():
                param.requires_grad = False
        elif (freeze_till is not None) and (freeze_till > 0):
            layers = list(model.children())
            for layer in layers[:-freeze_till]:
                for param in layer.parameters():
                    param.requires_grad = False

        # 2. Calculate flattened feature size dynamically from params_image_size ([H, W, C])
        h, w, c = image_size[0], image_size[1], image_size[2]
        with torch.no_grad():
            dummy_input = torch.zeros(1, c, h, w)
            flattened_size = model(dummy_input).view(1, -1).shape[1]

        # 3. Attach Flatten + Linear output layer
        # Note: No Softmax here because PyTorch's nn.CrossEntropyLoss() applies LogSoftmax internally
        full_model = nn.Sequential(
            model,
            nn.Flatten(),
            nn.Linear(flattened_size, classes)
        )

        print(full_model)
        return full_model

    def update_base_model(self):
        self.full_model = self._prepare_full_model(
            model=self.model,
            classes=self.config.params_classes,
            freeze_all=True,
            freeze_till=None,
            image_size=self.config.params_image_size
        )

        self.save_model(path=self.config.updated_base_model_path, model=self.full_model)

    @staticmethod
    def save_model(path: Path, model: nn.Module):
        # Saves the complete architecture + weights (replaces Keras model.save())
        torch.save(model, path)
