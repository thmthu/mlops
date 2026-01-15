import logging
from kfp.v2.dsl import Input, Output, Dataset, Model, Metrics, component


@component(
    base_image="us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-pipeline/training",
    output_component_file="model_builder.yaml"
)
def model_builder(
    processed_data: Input[Dataset],
    trained_model: Output[Model],
    training_metrics: Output[Metrics],
    model_params: dict
):
    """
    Builds and trains a Gradient Boosting Regressor for house price prediction.
    
    This component:
    - Splits data into train/validation sets
    - Trains GradientBoostingRegressor model
    - Evaluates on validation set
    - Saves model and metrics
    
    Args:
        processed_data: Input preprocessed dataset
        trained_model: Output artifact for trained model
        training_metrics: Output metrics from training
        model_params: Hyperparameters for model training
    """
    import pandas as pd
    import numpy as np
    import joblib
    import logging
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("*" * 70)
        logger.info("MODEL TRAINING PIPELINE INITIATED")
        logger.info("*" * 70)
        
        # Load processed dataset
        df = pd.read_csv(processed_data.path)
        logger.info(f"Loaded dataset with shape: {df.shape}")
        
        # Separate features and target
        target_variable = 'price'
        X = df.drop(columns=[target_variable])
        y = df[target_variable]
        
        logger.info(f"Feature matrix shape: {X.shape}")
        logger.info(f"Target vector shape: {y.shape}")
        
        # Split dataset - validation approach
        random_seed = model_params.get('random_state', 42)
        test_ratio = 0.2
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=test_ratio, 
            random_state=random_seed,
            shuffle=True
        )
        
        logger.info(f"Training set size: {len(X_train)} samples")
        logger.info(f"Validation set size: {len(X_val)} samples")
        
        # Initialize Gradient Boosting model
        logger.info("Configuring Gradient Boosting Regressor...")
        model = GradientBoostingRegressor(
            n_estimators=model_params.get('n_estimators', 150),
            learning_rate=model_params.get('learning_rate', 0.1),
            max_depth=model_params.get('max_depth', 5),
            min_samples_split=model_params.get('min_samples_split', 2),
            min_samples_leaf=model_params.get('min_samples_leaf', 1),
            random_state=random_seed,
            verbose=0
        )
        
        logger.info("Model hyperparameters:")
        for param, value in model.get_params().items():
            logger.info(f"  {param}: {value}")
        
        # Train the model
        logger.info("Training model on housing data...")
        model.fit(X_train, y_train)
        logger.info("Model training completed!")
        
        # Generate predictions on validation set
        y_pred_val = model.predict(X_val)
        
        # Compute evaluation metrics
        val_mse = mean_squared_error(y_val, y_pred_val)
        val_rmse = np.sqrt(val_mse)
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_r2 = r2_score(y_val, y_pred_val)
        
        # Log metrics to artifact
        training_metrics.log_metric("validation_mse", float(val_mse))
        training_metrics.log_metric("validation_rmse", float(val_rmse))
        training_metrics.log_metric("validation_r2", float(val_r2))
        
        logger.info("=" * 70)
        logger.info("VALIDATION METRICS")
        logger.info("=" * 70)
        logger.info(f"Mean Squared Error (MSE): {val_mse:.4f}")
        logger.info(f"Root Mean Squared Error (RMSE): {val_rmse:.4f}")
        logger.info(f"Mean Absolute Error (MAE): {val_mae:.4f}")
        logger.info(f"R² Score: {val_r2:.4f}")
        logger.info("=" * 70)
        
        # Persist trained model
        model_path = trained_model.path
        joblib.dump(model, model_path)
        logger.info(f"Trained model serialized to: {model_path}")
        
        logger.info("*" * 70)
        logger.info("MODEL TRAINING COMPLETED SUCCESSFULLY")
        logger.info("*" * 70)
        
    except Exception as error:
        logger.error("*" * 70)
        logger.error("TRAINING FAILED")
        logger.error("*" * 70)
        logger.error(f"Error: {str(error)}")
        raise
