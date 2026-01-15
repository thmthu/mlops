import logging
from kfp.v2.dsl import Input, Output, Model, Dataset, Metrics, HTML, component


@component(
    base_image="us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-pipeline/training",
    output_component_file="model_assessment.yaml"
)
def model_assessment(
    trained_model: Input[Model],
    processed_data: Input[Dataset],
    assessment_metrics: Output[Metrics],
    report_html: Output[HTML]
):
    """
    Comprehensive model evaluation with advanced visualizations.
    
    This component:
    - Loads trained model and test data
    - Generates predictions on full dataset
    - Computes comprehensive metrics
    - Creates advanced visualizations (residual plots, distribution plots)
    - Generates HTML report
    
    Args:
        trained_model: Input trained model artifact
        processed_data: Input processed dataset
        assessment_metrics: Output metrics artifact
        report_html: Output HTML report with visualizations
    """
    import pandas as pd
    import numpy as np
    import joblib
    import matplotlib.pyplot as plt
    import seaborn as sns
    import logging
    import base64
    from io import BytesIO
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("#" * 70)
        logger.info("MODEL ASSESSMENT PHASE INITIATED")
        logger.info("#" * 70)
        
        # Load model and dataset
        model = joblib.load(trained_model.path)
        df = pd.read_csv(processed_data.path)
        logger.info(f"Model and dataset loaded successfully")
        logger.info(f"Dataset shape: {df.shape}")
        
        # Prepare data for prediction
        X = df.drop('price', axis=1)
        y_actual = df['price']
        
        # Generate predictions
        logger.info("Generating predictions on full dataset...")
        y_predicted = model.predict(X)
        
        # Calculate comprehensive metrics
        mse_score = mean_squared_error(y_actual, y_predicted)
        rmse_score = np.sqrt(mse_score)
        mae_score = mean_absolute_error(y_actual, y_predicted)
        r2_value = r2_score(y_actual, y_predicted)
        mape_score = mean_absolute_percentage_error(y_actual, y_predicted) * 100
        
        # Calculate residuals
        residuals = y_actual - y_predicted
        
        # Log metrics
        assessment_metrics.log_metric("test_mse", float(mse_score))
        assessment_metrics.log_metric("test_rmse", float(rmse_score))
        assessment_metrics.log_metric("test_mae", float(mae_score))
        assessment_metrics.log_metric("test_r2", float(r2_value))
        assessment_metrics.log_metric("test_mape", float(mape_score))
        
        logger.info("=" * 70)
        logger.info("PERFORMANCE METRICS")
        logger.info("=" * 70)
        logger.info(f"MSE: {mse_score:.2f}")
        logger.info(f"RMSE: {rmse_score:.2f}")
        logger.info(f"MAE: {mae_score:.2f}")
        logger.info(f"R² Score: {r2_value:.6f}")
        logger.info(f"MAPE: {mape_score:.2f}%")
        logger.info("=" * 70)
        
        # Create visualizations with different style
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Model Assessment Dashboard - Housing Price Prediction', 
                     fontsize=18, fontweight='bold', y=0.995)
        
        # Plot 1: Residual Plot
        axes[0, 0].scatter(y_predicted, residuals, alpha=0.6, 
                           c=residuals, cmap='coolwarm', edgecolors='black', linewidth=0.5)
        axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Predicted Values', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Residuals', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Residual Analysis Plot', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.4)
        
        # Plot 2: Predicted vs Actual with density coloring
        from scipy.stats import gaussian_kde
        xy = np.vstack([y_actual, y_predicted])
        z = gaussian_kde(xy)(xy)
        scatter = axes[0, 1].scatter(y_actual, y_predicted, c=z, s=50, 
                                      cmap='viridis', alpha=0.6, edgecolors='black', linewidth=0.3)
        axes[0, 1].plot([y_actual.min(), y_actual.max()], 
                        [y_actual.min(), y_actual.max()], 
                        'r--', linewidth=2.5, label='Perfect Prediction')
        axes[0, 1].set_xlabel('Actual House Prices', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Predicted House Prices', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Prediction Accuracy Scatter', fontsize=14, fontweight='bold')
        axes[0, 1].legend(loc='upper left', fontsize=10)
        axes[0, 1].grid(True, alpha=0.4)
        plt.colorbar(scatter, ax=axes[0, 1], label='Density')
        
        # Plot 3: Residual Distribution
        axes[1, 0].hist(residuals, bins=40, color='skyblue', edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('Residual Value', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[1, 0].set_title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.4, axis='y')
        
        # Plot 4: Error Percentage Distribution
        error_percentages = (residuals / y_actual) * 100
        axes[1, 1].boxplot([error_percentages], vert=True, patch_artist=True,
                           boxprops=dict(facecolor='lightgreen', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(linewidth=1.5),
                           capprops=dict(linewidth=1.5))
        axes[1, 1].set_ylabel('Error Percentage (%)', fontsize=12, fontweight='bold')
        axes[1, 1].set_title('Prediction Error Distribution (Box Plot)', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.4, axis='y')
        axes[1, 1].set_xticklabels(['Model Errors'])
        
        plt.tight_layout()
        
        # Convert plot to base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=120, bbox_inches='tight')
        buffer.seek(0)
        visualization_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close()
        
        # Generate HTML report with different styling
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Housing Price Model - Assessment Report</title>
            <style>
                * {{
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }}
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 30px;
                    color: #333;
                }}
                .container {{
                    max-width: 1400px;
                    margin: 0 auto;
                    background: white;
                    border-radius: 15px;
                    box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                    overflow: hidden;
                }}
                .header {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 40px;
                    text-align: center;
                }}
                .header h1 {{
                    font-size: 36px;
                    margin-bottom: 10px;
                    text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
                }}
                .header p {{
                    font-size: 18px;
                    opacity: 0.9;
                }}
                .metrics-section {{
                    padding: 40px;
                    background: #f8f9fa;
                }}
                .metrics-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 25px;
                    margin-top: 20px;
                }}
                .metric-card {{
                    background: white;
                    padding: 25px;
                    border-radius: 12px;
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                    text-align: center;
                    transition: transform 0.3s ease;
                    border-left: 5px solid #667eea;
                }}
                .metric-card:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 6px 20px rgba(0,0,0,0.15);
                }}
                .metric-label {{
                    font-size: 14px;
                    color: #666;
                    text-transform: uppercase;
                    letter-spacing: 1px;
                    margin-bottom: 10px;
                    font-weight: 600;
                }}
                .metric-value {{
                    font-size: 32px;
                    color: #667eea;
                    font-weight: bold;
                }}
                .viz-section {{
                    padding: 40px;
                }}
                .viz-section h2 {{
                    color: #333;
                    margin-bottom: 25px;
                    font-size: 28px;
                    border-bottom: 3px solid #667eea;
                    padding-bottom: 10px;
                }}
                .viz-container {{
                    text-align: center;
                    background: white;
                    padding: 20px;
                    border-radius: 12px;
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                }}
                .viz-container img {{
                    max-width: 100%;
                    height: auto;
                    border-radius: 8px;
                }}
                .footer {{
                    background: #2d3748;
                    color: white;
                    text-align: center;
                    padding: 20px;
                    font-size: 14px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🏠 Housing Price Prediction Model</h1>
                    <p>Comprehensive Performance Assessment Report</p>
                </div>
                
                <div class="metrics-section">
                    <h2 style="color: #333; font-size: 28px; margin-bottom: 10px;">📊 Model Performance Metrics</h2>
                    <div class="metrics-grid">
                        <div class="metric-card">
                            <div class="metric-label">Mean Squared Error</div>
                            <div class="metric-value">{mse_score:.2f}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Root MSE</div>
                            <div class="metric-value">{rmse_score:.2f}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">Mean Abs Error</div>
                            <div class="metric-value">{mae_score:.2f}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">R² Score</div>
                            <div class="metric-value">{r2_value:.4f}</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">MAPE</div>
                            <div class="metric-value">{mape_score:.2f}%</div>
                        </div>
                    </div>
                </div>
                
                <div class="viz-section">
                    <h2>📈 Visual Analysis Dashboard</h2>
                    <div class="viz-container">
                        <img src="data:image/png;base64,{visualization_base64}" alt="Model Assessment Visualizations">
                    </div>
                </div>
                
                <div class="footer">
                    <p>Generated by MLOps Housing Price Prediction Pipeline | Gradient Boosting Model</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        # Save HTML report
        with open(report_html.path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Assessment report saved to: {report_html.path}")
        logger.info("#" * 70)
        logger.info("MODEL ASSESSMENT COMPLETED SUCCESSFULLY")
        logger.info("#" * 70)
        
    except Exception as error:
        logger.error("#" * 70)
        logger.error("ASSESSMENT FAILED")
        logger.error("#" * 70)
        logger.error(f"Error: {str(error)}")
        raise
