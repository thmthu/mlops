from kfp.v2.dsl import component, Dataset, Model, Input, Output, Metrics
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
    output_component_file="training.yaml"
)
def training(
    preprocessed_dataset: Input[Dataset],
    model: Output[Model],
    metrics: Output[Metrics],
    hyperparameters: dict
):
    """
    Trains the model on the preprocessed dataset.
    
    Args:
        preprocessed_dataset: Input preprocessed dataset
        model: Output artifact for the trained model
        metrics: Output artifact for training metrics
        hyperparameters: Dictionary of hyperparameters
    """
    import pandas as pd
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    import logging
    
    try:
        logging.info("Starting model training...")
        
        # Load preprocessed dataset
        df = pd.read_csv(preprocessed_dataset.path)
        logging.info(f"Loaded preprocessed dataset with {len(df)} rows and {len(df.columns)} columns")

        # 1. Split features and target
        X = df.drop('price', axis=1)
        y = df['price']
        logging.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        
        # 2. Split into train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=0.2, 
            random_state=hyperparameters.get('random_state', 42)
        )
        logging.info(f"Train set: {len(X_train)}, Validation set: {len(X_val)}")
        
        # 3. Initialize and train the Random Forest model
        rf_model = RandomForestRegressor(
            n_estimators=hyperparameters.get('n_estimators', 100),
            max_depth=hyperparameters.get('max_depth', 10),
            random_state=hyperparameters.get('random_state', 42)
        )
        logging.info("Training model...")
        rf_model.fit(X_train, y_train)
        
        # 4. Make predictions on validation set
        y_pred = rf_model.predict(X_val)
        
        # 5. Calculate metrics
        mse = mean_squared_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        # Log metrics
        metrics.log_metric("mse", mse)
        metrics.log_metric("r2_score", r2)
        
        # 6. Save the model.
        joblib.dump(rf_model, model.path)
        logging.info(f"Model saved to: {model.path}")
        logging.info(f"Validation MSE: {mse:.2f}")
        logging.info(f"Validation R2: {r2:.2f}")
        
    except Exception as e:
        logging.error(f"Error in training: {str(e)}")
        raise
