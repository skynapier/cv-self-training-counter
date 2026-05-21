"""Module 3: YOLO training, prediction, and self-training loop."""

from object_counter.training.train import train_model
from object_counter.training.predict import predict_and_label
from object_counter.training.dataset import split_dataset, create_dataset_yaml
from object_counter.training.loop import self_train

__all__ = ["train_model", "predict_and_label", "split_dataset", "create_dataset_yaml", "self_train"]
