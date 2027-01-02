import os 
from CNNClassifier import logger
from CNNClassifier.utils.common import get_size
from torch.utils.data import DataLoader , random_split
from CNNClassifier.entity.config_entity import DataIngestionConfig
from pathlib import Path




from CNNClassifier.entity.config_entity import DataIngestionConfig
class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def verify_data(self) -> Path:
        """
        Verifies that the dataset already exists inside artifacts
        Replaces download_file() and extract_zip_file()
        """
        try:
            data_path = self.config.data_dir

            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Dataset not found at {data_path}")

            logger.info(f"Verified local dataset inside artifacts at: {data_path}")
            return data_path

        except Exception as e:
            logger.error(f"Error verifying data ingestion: {e}")
            raise e
