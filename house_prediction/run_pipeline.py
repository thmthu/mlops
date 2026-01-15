import sys
import os
from kfp.v2 import dsl, compiler
from kfp.v2.dsl import pipeline
from google.cloud import aiplatform

# Add source directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import pipeline components with new names
from src.load_dataset import load_dataset
from src.feature_engineering import feature_engineering
from src.model_builder import model_builder
from src.model_assessment import model_assessment

# Google Cloud Configuration
# TODO: Update these values for your GCP project
GCP_PROJECT_ID = "fiery-bay-480409-s5"
GCP_REGION = "us-central1"
GCS_BUCKET = "gs://mlops-housing-data-2025"  # TODO: Create this bucket!
PIPELINE_NAME = "housing-price-prediction-pipeline"
PIPELINE_STORAGE = f"{GCS_BUCKET}/pipeline_artifacts"


@pipeline(
    name=PIPELINE_NAME,
    pipeline_root=PIPELINE_STORAGE,
    description="End-to-end ML pipeline for predicting housing prices using Gradient Boosting"
)
def housing_price_ml_pipeline():
    """
    Complete ML pipeline for housing price prediction.
    
    Pipeline Architecture:
    ┌─────────────────┐
    │  Load Dataset   │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │Feature Engineer │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  Model Builder  │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │Model Assessment │
    └─────────────────┘
    
    Steps:
    1. Load Dataset: Fetch housing data from GCS
    2. Feature Engineering: Transform and scale features
    3. Model Builder: Train Gradient Boosting model
    4. Model Assessment: Evaluate and visualize results
    """
    
    # Step 1: Load data from GCS
    load_task = load_dataset()
    
    # Step 2: Feature engineering on raw data
    feature_task = feature_engineering(
        raw_data=load_task.outputs["output_data"]
    )
    
    # Step 3: Build and train model
    # Note: Using GradientBoosting with custom hyperparameters
    train_task = model_builder(
        processed_data=feature_task.outputs["processed_data"],
        model_params={
            "n_estimators": 150,
            "learning_rate": 0.1,
            "max_depth": 5,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42
        }
    )
    
    # Step 4: Comprehensive model assessment
    assess_task = model_assessment(
        trained_model=train_task.outputs["trained_model"],
        processed_data=feature_task.outputs["processed_data"]
    )


def execute_pipeline():
    """
    Compile and submit the pipeline to Vertex AI Pipelines.
    
    This function:
    1. Compiles the pipeline to JSON specification
    2. Initializes Vertex AI client
    3. Submits pipeline job for execution
    4. Provides monitoring link
    """
    
    print("=" * 80)
    print("HOUSING PRICE PREDICTION - ML PIPELINE DEPLOYMENT")
    print("=" * 80)
    
    # Compile pipeline to JSON
    pipeline_json = "housing_price_ml_pipeline.json"
    print(f"\n[1/3] Compiling pipeline to: {pipeline_json}")
    
    compiler.Compiler().compile(
        pipeline_func=housing_price_ml_pipeline,
        package_path=pipeline_json
    )
    
    print(f"✓ Pipeline compiled successfully!")
    print(f"✓ Specification saved to: {pipeline_json}")
    
    # Initialize Vertex AI
    print(f"\n[2/3] Initializing Vertex AI Pipelines...")
    print(f"  Project: {GCP_PROJECT_ID}")
    print(f"  Region: {GCP_REGION}")
    
    aiplatform.init(
        project=GCP_PROJECT_ID, 
        location=GCP_REGION
    )
    
    print(f"✓ Vertex AI initialized successfully!")
    
    # Submit pipeline job
    print(f"\n[3/3] Submitting pipeline job to Vertex AI...")
    
    job = aiplatform.PipelineJob(
        display_name=f"{PIPELINE_NAME}-execution",
        template_path=pipeline_json,
        pipeline_root=PIPELINE_STORAGE,
        enable_caching=False  # Disable caching for fresh runs
    )
    
    print(f"✓ Pipeline job created!")
    print(f"\nExecuting pipeline...")
    
    job.run(
        service_account=None,
        sync=True  # Wait for completion
    )
    
    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION COMPLETED!")
    print("=" * 80)
    print(f"\n📊 View results in Vertex AI Console:")
    print(f"https://console.cloud.google.com/vertex-ai/pipelines/runs")
    print(f"\nPipeline Job Name: {job.display_name}")
    print(f"Pipeline Root: {PIPELINE_STORAGE}")
    print("=" * 80)


if __name__ == "__main__":
    """
    Main entry point for pipeline execution.
    
    Prerequisites:
    1. Create GCS bucket: gs://mlops-housing-data-2025
    2. Upload Housing.csv to: gs://mlops-housing-data-2025/data/Housing.csv
    3. Build and push Docker image with dependencies
    4. Authenticate with GCP: gcloud auth application-default login
    
    Run:
        python run_pipeline.py
    """
    
    try:
        execute_pipeline()
    except Exception as e:
        print("\n" + "!" * 80)
        print("PIPELINE EXECUTION FAILED")
        print("!" * 80)
        print(f"Error: {str(e)}")
        print("\nPlease check:")
        print(f"  1. GCS bucket exists: {GCS_BUCKET}")
        print(f"  2. Data file exists: {GCS_BUCKET}/data/Housing.csv")
        print(f"  3. Docker image is built and pushed")
        print(f"  4. GCP authentication is configured")
        print("!" * 80)
        raise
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
