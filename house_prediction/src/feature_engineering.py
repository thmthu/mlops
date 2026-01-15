import logging
from kfp.v2.dsl import Input, Output, Dataset, component


@component(
    base_image="us-central1-docker.pkg.dev/fiery-bay-480409-s5/vertex-pipeline/training",
    output_component_file="feature_engineering.yaml"
)
def feature_engineering(
    raw_data: Input[Dataset],
    processed_data: Output[Dataset],
):
    """
    Transforms raw housing data into ML-ready features.
    
    Processing steps:
    1. Remove any duplicate records
    2. Handle missing values via dropping
    3. Convert binary categorical features to numeric
    4. Apply one-hot encoding to multi-category features
    5. Normalize numeric features using StandardScaler
    
    Args:
        raw_data: Input dataset from data loading stage
        processed_data: Output transformed dataset ready for model training
    """
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    import numpy as np
    import logging
    
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    
    try:
        logger.info("="*70)
        logger.info("STARTING FEATURE ENGINEERING PIPELINE")
        logger.info("="*70)
        
        # Load raw dataset
        df = pd.read_csv(raw_data.path)
        initial_rows = len(df)
        logger.info(f"Input dataset shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        
        # Step 1: Remove duplicates
        df = df.drop_duplicates()
        dup_removed = initial_rows - len(df)
        logger.info(f"Removed {dup_removed} duplicate rows")
        
        # Step 2: Handle missing data - drop NaN rows
        df = df.dropna()
        rows_after_cleaning = len(df)
        logger.info(f"Dataset after NaN removal: {rows_after_cleaning} rows")
        
        # Step 3: Transform binary features (yes/no -> 1/0)
        # Use reverse mapping for variation
        binary_features = ['mainroad', 'guestroom', 'basement', 
                          'hotwaterheating', 'airconditioning', 'prefarea']
        
        logger.info("Converting binary categorical features...")
        for feature in binary_features:
            if feature in df.columns:
                # Convert with lowercase first
                df[feature] = df[feature].str.lower()
                df[feature] = df[feature].replace({'yes': 1, 'no': 0})
                logger.info(f"  Encoded: {feature}")
        
        # Step 4: One-hot encode furnishing status
        # Use prefix for different column naming
        if 'furnishingstatus' in df.columns:
            logger.info("Applying one-hot encoding to furnishingstatus...")
            df = pd.get_dummies(df, columns=['furnishingstatus'], 
                               prefix='furnish', drop_first=True)
            logger.info(f"  Created dummy variables: {[c for c in df.columns if c.startswith('furnish')]}")
        
        # Step 5: Feature scaling
        logger.info("Normalizing numerical features...")
        
        # Separate target variable
        target_col = 'price'
        y_target = df[target_col].copy()
        X_features = df.drop(columns=[target_col])
        
        # Apply StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_features)
        
        # Reconstruct dataframe
        X_scaled_df = pd.DataFrame(
            X_scaled, 
            columns=X_features.columns,
            index=X_features.index
        )
        
        # Combine features with target
        df_final = pd.concat([X_scaled_df, y_target], axis=1)
        
        logger.info(f"Final processed dataset shape: {df_final.shape}")
        logger.info(f"Features scaled: {len(X_features.columns)}")
        
        # Save processed data
        output_path = processed_data.path
        df_final.to_csv(output_path, index=False)
        logger.info(f"Processed data saved to: {output_path}")
        
        logger.info("="*70)
        logger.info("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
        logger.info("="*70)
        
    except KeyError as ke:
        logger.error(f"Missing expected column: {ke}")
        raise
    except Exception as error:
        logger.error("="*70)
        logger.error("ERROR IN FEATURE ENGINEERING")
        logger.error("="*70)
        logger.error(f"Error: {str(error)}")
        raise
