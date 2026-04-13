from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn


class PyTorchTrainerInterface(ABC):
    @abstractmethod
    def fit(self, data_dictionary: dict[str, pd.DataFrame], splits: list[str]) -> None:
        """
        :param data_dictionary: the dictionary constructed by DataHandler to hold
        all the training and test data/labels.
        :param splits: splits to use in training, splits must contain "train",
        optional "test" could be added by setting freqai.data_split_parameters.test_size > 0
        in the config file.

         - Calculates the predicted output for the batch using the PyTorch model.
         - Calculates the loss between the predicted and actual output using a loss function.
         - Computes the gradients of the loss with respect to the model's parameters using
           backpropagation.
         - Updates the model's parameters using an optimizer.
        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """
        - Saving any nn.Module state_dict
        - Saving model_meta_data, this dict should contain any additional data that the
          user needs to store. e.g class_names for classification models.
        """

    def load(self, path: Path) -> Any:
        """
        :param path: path to zip file.
        :returns: pytorch model.
        """
        checkpoint = self.load_model(path)
        return self.load_from_checkpoint(checkpoint)

    def load_model(self, path: Path) -> Any:
        """
        Load a checkpoint and return the state dicts
        """
        checkpoint = torch.load(path, weights_only=True)
        return checkpoint

    def load_model_and_model_meta_data(
        self, path: Path
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Load a checkpoint and return the model state dict and model meta data
        """
        checkpoint = self.load_model(path)
        return checkpoint["model_state_dict"], checkpoint["model_meta_data"]

    @abstractmethod
    def load_from_checkpoint(self, checkpoint: dict) -> nn.Module:
        """
        when using continual_learning, DataDrawer will load the dictionary
        (containing state dicts and model_meta_data) by calling torch.load(path).
        you can access this dict from any class that inherits IFreqaiModel by calling
        get_init_model method.
        :checkpoint checkpoint: dict containing the model & optimizer state dicts,
        model_meta_data, etc..
        """
