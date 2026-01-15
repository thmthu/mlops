from kfp.v2.dsl import component, Dataset, Input, Output
import logging

# Project configuration
PROJECT_ID = "fiery-bay-480409-s5"
REGION = "us-central1"
REPOSITORY = "vertex-ai-pipeline-example"
IMAGE_NAME = "training"
IMAGE_TAG = "latest"

BASE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPOSITORY}/{IMAGE_NAME}:{IMAGE_TAG}"


@component(
    base_image=BASE_IMAGE,
    output_component_file="preprocessing.yaml"
)
def preprocessing(
    input_dataset: Input[Dataset],
    preprocessed_dataset: Output[Dataset],
):
    """
    Preprocesses the dataset for training.
    
    Args:
        input_dataset: Input dataset from the data ingestion step
        preprocessed_dataset: Output artifact for the preprocessed dataset
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    import logging
    
    try:
        logging.info("Starting data preprocessing...")
        
        # Load the dataset
        df = pd.read_csv(input_dataset.path)
        logging.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns")

        # 1. Handle missing values
        df = df.dropna()
        logging.info(f"After dropping NaN: {len(df)} rows")
        
        # 2. Encode categorical features - binary columns (yes/no -> 1/0)
        binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].map({'yes': 1, 'no': 0})
        logging.info("Binary columns encoded")
        
        # 3. One-hot encode 'furnishingstatus' column
        if 'furnishingstatus' in df.columns:
            df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)
            logging.info("Furnishing status encoded")
        
        # 4. Scale numerical features (excluding 'price' target column)
        scaler = StandardScaler()
        target = df['price']
        features = df.drop('price', axis=1)
        
        features_scaled = pd.DataFrame(
            scaler.fit_transform(features), 
            columns=features.columns
        )
        
        # Combine scaled features with target
        df_processed = pd.concat([features_scaled, target.reset_index(drop=True)], axis=1)
        
        # Save preprocessed dataset
        df_processed.to_csv(preprocessed_dataset.path, index=False)
        logging.info(f"Preprocessed dataset saved to: {preprocessed_dataset.path}")
        logging.info(f"Final shape: {df_processed.shape}")
        
    except Exception as e:
        logging.error(f"Error in preprocessing: {str(e)}")
        raise
