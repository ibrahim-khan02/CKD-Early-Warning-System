from CNNClassifier.config.configuration import ConfigurationManager




from CNNClassifier.components.prepare_base_model import PrepareBaseModel
from CNNClassifier.entity.config_entity import PrepareBaseModelConfig
from CNNClassifier import logger
from CNNClassifier.config.configuration import ConfigurationManager


STAGE_NAME='Prepare Base Model'

class prepareBaseModelTrainingPipeline:
  def __init__(self):
          pass
  
  def main(self):
       config = ConfigurationManager()
       prepare_base_model_config = config.get_prepare_base_model_config()
       prepare_base_model = PrepareBaseModel(config = prepare_base_model_config)
       prepare_base_model.get_base_model()
       prepare_base_model.update_base_model()

       
if __name__ == '__main__':
       
           try:
               logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
               obj = prepareBaseModelTrainingPipeline()
               obj.main()
               logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
           except Exception as e:
               logger.exception(e)
               raise e
       
       
