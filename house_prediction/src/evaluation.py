from kfp.v2.dsl import component, Dataset, Model, Input, Output, Metrics, HTML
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
    output_component_file="evaluation.yaml"
)
def evaluation(
    model: Input[Model],
    preprocessed_dataset: Input[Dataset],
    metrics: Output[Metrics],
    html: Output[HTML]
):
    """
    Evaluates the model's performance and generates visualizations.
    
    Args:
        model: Input trained model
        preprocessed_dataset: Input preprocessed dataset
        metrics: Output artifact for evaluation metrics
        html: Output artifact for visualization HTML
    """
    import pandas as pd
    import joblib
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import logging
    import base64
    from io import BytesIO

    try:
        logging.info("Starting model evaluation...")
        
        # 1. Load the model and dataset
        rf_model = joblib.load(model.path)
        df = pd.read_csv(preprocessed_dataset.path)
        logging.info(f"Loaded model and dataset with {len(df)} rows")
        
        # 2. Make predictions
        X = df.drop('price', axis=1)
        y_true = df['price']
        y_pred = rf_model.predict(X)
        logging.info(f"Generated predictions for {len(y_pred)} samples")
        
        # 3. Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # 4. Save the metrics.
        metrics.log_metric("evaluation_mse", mse)
        metrics.log_metric("evaluation_rmse", rmse)
        metrics.log_metric("evaluation_mae", mae)
        metrics.log_metric("evaluation_r2_score", r2)
        
        logging.info(f"Evaluation MSE: {mse:.2f}")
        logging.info(f"Evaluation RMSE: {rmse:.2f}")
        logging.info(f"Evaluation MAE: {mae:.2f}")
        logging.info(f"Evaluation R2: {r2:.4f}")
        
        # 5. Create visualizations - Actual vs Predicted plot
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidths=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Price', fontsize=12)
        plt.ylabel('Predicted Price', fontsize=12)
        plt.title('Model Performance: Actual vs Predicted House Prices', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # Save plot to base64 string
        buffer = BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight')
        buffer.seek(0)
        plot_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()
        
        # OPTIONAL: 6. Save the HTML report.
        html_content = f"""
        <html>
        <head>
            <title>Model Evaluation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; }}
                .metrics {{ background-color: #f0f0f0; padding: 15px; border-radius: 5px; }}
                .metric {{ margin: 10px 0; }}
                img {{ max-width: 100%; height: auto; }}
            </style>
        </head>
        <body>
            <h1>House Price Prediction - Model Evaluation Report</h1>
            <div class="metrics">
                <h2>Performance Metrics</h2>
                <div class="metric"><strong>Mean Squared Error (MSE):</strong> {mse:.2f}</div>
                <div class="metric"><strong>Root Mean Squared Error (RMSE):</strong> {rmse:.2f}</div>
                <div class="metric"><strong>Mean Absolute Error (MAE):</strong> {mae:.2f}</div>
                <div class="metric"><strong>R² Score:</strong> {r2:.4f}</div>
            </div>
            <h2>Actual vs Predicted Prices</h2>
            <img src="data:image/png;base64,{plot_base64}" alt="Actual vs Predicted Plot">
        </body>
        </html>
        """
        
        with open(html.path, 'w') as f:
            f.write(html_content)
        
        logging.info(f"Evaluation report saved to: {html.path}")
        
    except Exception as e:
        logging.error(f"Error in evaluation: {str(e)}")
        raise
