from kfp.v2 import dsl
from kfp.v2.dsl import pipeline
from kfp.v2 import compiler
from google.cloud import aiplatform
import sys
import os

# Add src to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import components
from src.data_ingestion import data_ingestion
from src.preprocessing import preprocessing
from src.training import training
from src.evaluation import evaluation

# TODO: Configure these variables according to your Google Cloud project
PROJECT_NAME = "fiery-bay-480409-s5"
LOCATION = "us-central1"
BUCKET_NAME = "gs://housing_2505"  # TODO: Update with your bucket name
PIPELINE_ROOT_FOLDER = "pipeline_root_houseprice"
PIPELINE_ROOT = f"{BUCKET_NAME}/{PIPELINE_ROOT_FOLDER}"


@pipeline(
    name="houseprice_pipeline",
    pipeline_root=PIPELINE_ROOT
)
def houseprice_pipeline():
    """
    Main pipeline that orchestrates the ML workflow for house price prediction.
    
    Pipeline steps:
    1. Data Ingestion: Load dataset from GCS
    2. Preprocessing: Clean and prepare data
    3. Training: Train RandomForest model
    4. Evaluation: Evaluate model performance
    """
    # Define the components
    ingestion_task = data_ingestion()
    
    preprocessing_task = preprocessing(
        input_dataset=ingestion_task.outputs["dataset"]
    )
    
    training_task = training(
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"],
        hyperparameters={
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42
        }
    )
    
    evaluation_task = evaluation(
        model=training_task.outputs["model"],
        preprocessed_dataset=preprocessing_task.outputs["preprocessed_dataset"]
    )


def compile_and_run_pipeline():
    """
    Compile the pipeline and submit it to Vertex AI for execution.
    """
    print("Compiling pipeline...")
    
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=houseprice_pipeline,
        package_path='houseprice_pipeline.json'
    )
    
    print("Pipeline compiled successfully!")
    print(f"Pipeline definition saved to: houseprice_pipeline.json")
    
    # Initialize Vertex AI
    print(f"Initializing Vertex AI with project: {PROJECT_NAME}, location: {LOCATION}")
    aiplatform.init(project=PROJECT_NAME, location=LOCATION)
    
    # Run the pipeline
    print("Submitting pipeline job to Vertex AI...")
    pipeline_job = aiplatform.PipelineJob(
        display_name="houseprice_pipeline_job",
        template_path="houseprice_pipeline.json",
        pipeline_root=PIPELINE_ROOT
    )
    
    print("Starting pipeline execution...")
    pipeline_job.run()
    
    print("Pipeline job submitted successfully!")
    print(f"Monitor the pipeline at: https://console.cloud.google.com/vertex-ai/pipelines")


if __name__ == "__main__":
    """
    Main entry point for the pipeline execution.
    
    Before running this script, make sure to:
    1. Update PROJECT_NAME, LOCATION, and BUCKET_NAME variables above
    2. Update BASE_IMAGE in all component files (data_ingestion.py, preprocessing.py, training.py, evaluation.py)
    3. Build and push the Docker image to Artifact Registry
    4. Upload the Housing.csv dataset to your GCS bucket
    5. Authenticate with gcloud CLI: gcloud auth application-default login
    """
    try:
        compile_and_run_pipeline()
    except Exception as e:
        print(f"Error running pipeline: {str(e)}")
        raise
