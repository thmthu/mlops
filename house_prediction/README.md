# Housing Price Prediction - Vertex AI Pipeline

## Project Structure
```
house_prediction/
├── Dockerfile
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── training.py
│   └── evaluation.py
└── run_pipeline.py
```

## Setup Instructions

### 1. Configure Variables
Update the following variables in your files:

#### In `run_pipeline.py`:
```python
PROJECT_NAME = "your-project-id"
LOCATION = "europe-west1"
BUCKET_NAME = "gs://housing_2505"
```

#### In all component files (`data_ingestion.py`, `preprocessing.py`, `training.py`, `evaluation.py`):
```python
BASE_IMAGE = "europe-west1-docker.pkg.dev/your-project-id/vertex-ai-pipeline-example/training:latest"
BUCKET_NAME = "gs://housing_2505"  # Only needed in data_ingestion.py
```

### 2. Build and Push Docker Image

```powershell
# Set environment variables
$PROJECT_ID="your-project-id"
$REGION="europe-west1"
$REPOSITORY="vertex-ai-pipeline-example"
$IMAGE_NAME="training"
$IMAGE_TAG="latest"

# Create Artifact Registry repository
gcloud beta artifacts repositories create $REPOSITORY `
    --repository-format=docker `
    --location=$REGION `
    --description="Repository for Vertex AI pipeline components"

# Configure Docker authentication
gcloud auth configure-docker "$REGION-docker.pkg.dev"

# Build Docker image (use --platform linux/amd64 on macOS)
cd house_prediction
docker build --platform linux/amd64 -t "$IMAGE_NAME:$IMAGE_TAG" .

# Tag the image
docker tag "$IMAGE_NAME:$IMAGE_TAG" `
    "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE_NAME:$IMAGE_TAG"

# Push to Artifact Registry
docker push "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE_NAME:$IMAGE_TAG"
```

### 3. Upload Dataset to GCS

```powershell
# Create GCS bucket
$BUCKET_NAME="housing_2505"
gsutil mb -l europe-west1 "gs://$BUCKET_NAME"

# Upload dataset
gsutil cp ../data/Housing.csv "gs://$BUCKET_NAME/data/"
```

### 4. Run the Pipeline

```powershell
# Authenticate with gcloud
gcloud auth application-default login

# Run the pipeline
python run_pipeline.py
```

## Notes
- Make sure Docker Desktop is running before building images
- The dataset should be downloaded from Kaggle and placed in the `data/` folder
- Monitor pipeline execution in Google Cloud Console: Vertex AI > Pipelines
