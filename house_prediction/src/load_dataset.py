import logging
import traceback
import os
from kfp.v2.dsl import component, Output, Dataset

# Hard-coded configuration - NOTE: Update bucket name before running!
GCS_BUCKET = "gs://mlops-housing-data-2025"  # TODO: Create this bucket in GCS
DATA_FILE = "Housing.csv"


@component(
    base_image="us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-pipeline/training",
    output_component_file="load_dataset.yaml"
)
def load_dataset(output_data: Output[Dataset]):
    """
    Component to fetch housing data from Google Cloud Storage.
    
    This component:
    - Connects to GCS bucket
    - Reads CSV file containing housing data
    - Saves to output artifact for downstream processing
    
    Args:
        output_data: Dataset artifact to store raw housing data
    """
    import sys
    import fsspec
    import pandas as pd
    import logging
    
    GCS_BUCKET = "gs://mlops-housing-data-2025"
    DATA_FILE = "Housing.csv"
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("="*60)
        logger.info("INITIATING DATA LOAD OPERATION")
        logger.info("="*60)
        
        # Construct full path to data file
        data_source = f"{GCS_BUCKET}/data/{DATA_FILE}"
        logger.info(f"Data source location: {data_source}")
        
        # Read data from GCS
        logger.info("Fetching data from cloud storage...")
        housing_df = pd.read_csv(data_source)
        
        # Log dataset information
        row_count, col_count = housing_df.shape
        logger.info(f"Successfully loaded dataset:")
        logger.info(f"  - Rows: {row_count}")
        logger.info(f"  - Columns: {col_count}")
        logger.info(f"  - Column names: {list(housing_df.columns)}")
        logger.info(f"  - Memory usage: {housing_df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        
        # Write to output artifact
        output_path = output_data.path
        logger.info(f"Writing dataset to artifact path: {output_path}")
        housing_df.to_csv(output_path, index=False)
        
        logger.info("="*60)
        logger.info("DATA LOAD COMPLETED SUCCESSFULLY")
        logger.info("="*60)
        
    except FileNotFoundError as fnf_error:
        logger.error(f"Data file not found: {fnf_error}")
        logger.error(f"Please verify bucket '{GCS_BUCKET}' exists and contains '{DATA_FILE}'")
        sys.exit(1)
    except Exception as error:
        logger.error("="*60)
        logger.error("CRITICAL ERROR DURING DATA LOAD")
        logger.error("="*60)
        logger.error(f"Error type: {type(error).__name__}")
        logger.error(f"Error message: {str(error)}")
        logger.error("Stack trace:")
        logger.error(traceback.format_exc())
        sys.exit(1)
