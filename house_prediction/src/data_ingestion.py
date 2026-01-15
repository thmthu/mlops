from kfp.v2.dsl import component, Dataset, Output
import logging

# Project configuration
PROJECT_ID = "fiery-bay-480409-s5"
REGION = "us-central1"
REPOSITORY = "vertex-ai-pipeline-example"
IMAGE_NAME = "training"
IMAGE_TAG = "latest"

BASE_IMAGE = "us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-ai-pipeline-example/training"

# TODO: Define BUCKET_NAME variable
# Example: BUCKET_NAME = "gs://housing_2505"
BUCKET_NAME = "gs://housing_2505"


@component(
    base_image="us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-ai-pipeline-example/training",
    output_component_file="data_ingestion.yaml"
)
def data_ingestion(
    dataset: Output[Dataset]
):
    """
    Loads and prepares the house price dataset.
    
    Args:
        dataset: Output artifact to store the prepared dataset
    """
    import pandas as pd
    import os
    import sys
    import traceback
    import fsspec
    import logging
    BUCKET_NAME = "gs://housing_2505"

    try:
        logging.info("Starting data ingestion...")
        
        # TO DO:
        # 1. Load the dataset from the GCS bucket.
        # Example:
        # gcs_path = f"{BUCKET_NAME}/data/Housing.csv"
        # df = pd.read_csv(gcs_path)
        
        gcs_path = f"{BUCKET_NAME}/data/Housing.csv"
        df = pd.read_csv(gcs_path)
        
        # 2. Save the dataset to the output artifact.
        # Save the dataset
        logging.info(f"Saving dataset to {dataset.path}...")
        df.to_csv(dataset.path, index=False)
        logging.info(f"Dataset saved successfully with {len(df)} rows")
        
    except Exception as e:
        logging.error(f"Error in data ingestion: {str(e)}")
        logging.error(traceback.format_exc())
        raise
