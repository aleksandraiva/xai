# src/counterfactual_explainer.py
import numpy as np
import pandas as pd
import dice_ml
import warnings

class TabularDiceExplainer:
    def __init__(self, model, X_train, feature_names, mode="regression", target_name="target"):
        """
        Wrapper for DiCE (Diverse Counterfactual Explanations).
        """
        self.model = model
        self.target_name = target_name
        
        # FIX: DiCE specifically requires 'regressor' or 'classifier'
        if mode == "regression":
            self.mode = "regressor"
        elif mode == "classification":
            self.mode = "classifier"
        else:
            self.mode = mode # Fallback
        
        # 1. Prepare Data for DiCE
        # DiCE requires a Pandas DataFrame with proper column names
        if isinstance(X_train, np.ndarray):
            # Ensure feature_names exists and matches dimensions
            if feature_names is None or len(feature_names) != X_train.shape[1]:
                print(f"Feature names mismatch or missing. Expected {X_train.shape[1]} features, got {len(feature_names) if feature_names else 0}")
                # Generate default names
                feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
            
            self.feature_names = feature_names 
            print(f"Feature names set: {self.feature_names}")
            self.df_train = pd.DataFrame(X_train, columns=feature_names)
        else:
            self.df_train = X_train.copy()
            # Extract feature names from DataFrame
            if feature_names is None:
                self.feature_names = [col for col in self.df_train.columns if col != target_name]
            else:
                self.feature_names = feature_names
            print(f"Feature names set: {self.feature_names}")
            
        # Add a dummy target column if it doesn't exist (DiCE requirement)
        if self.target_name not in self.df_train.columns:
            try:
                if "class" in mode:
                    if hasattr(model, "predict"):
                        preds = model.predict(X_train if isinstance(X_train, np.ndarray) else X_train.values)
                    else: 
                        preds = np.zeros(len(X_train))
                else:
                    preds = model.predict(X_train if isinstance(X_train, np.ndarray) else X_train.values).flatten()
            except Exception as e:
                print(f"Could not generate predictions for target column: {e}")
                preds = np.zeros(len(self.df_train))
            
            self.df_train[self.target_name] = preds

        # 2. Initialize DiCE Data Object
        self.dice_data = dice_ml.Data(
            dataframe=self.df_train,
            continuous_features=self.feature_names,  # Use self.feature_names
            outcome_name=self.target_name
        )

        # 3. Initialize DiCE Model Object
        self.dice_model = dice_ml.Model(
            model=model, 
            backend="sklearn", 
            model_type=self.mode
        )

        # 4. Initialize DiCE Explainer
        self.exp = dice_ml.Dice(self.dice_data, self.dice_model, method="random")
        print(f"✅ DiCE Explainer initialized in {self.mode} mode with {len(self.feature_names)} features.")


    def explain_instance(self, query_instance, total_CFs=3, desired_range=None):
        """
        Generate counterfactuals for a single instance.
        
        Args:
            query_instance: Numpy array (shape (n_features,))
            total_CFs: Number of counterfactuals to generate.
            desired_range: List [min, max] for regression targets.
        """
        # Convert single numpy instance to DataFrame
        query_df = pd.DataFrame([query_instance], columns=self.feature_names)
        
        try:
            # Prepare arguments for DiCE
            kwargs = {"total_CFs": total_CFs}
            
            if "class" in self.mode:
                # Classification: Flip the class
                kwargs["desired_class"] = "opposite"
            else:
                # Regression: Use range if provided
                if desired_range is not None:
                    kwargs["desired_range"] = desired_range
                else:
                    # If no range provided for regression, DiCE defaults usually work,
                    # but sometimes explicit ranges are safer. We leave it empty to let DiCE decide.
                    pass

            dice_exp = self.exp.generate_counterfactuals(query_df, **kwargs)
            return dice_exp
            
        except Exception as e:
            return f"Error generating counterfactuals: {str(e)}"

    def format_explanation_text(self, dice_exp, original_pred):
        """Parse DiCE object into a readable string."""
        if isinstance(dice_exp, str): 
            return dice_exp
            
        try:
            # Visualize returns a pandas DF of the CFs
            cf_df = dice_exp.cf_examples_list[0].final_cfs_df
            
            summary = "Counterfactual Analysis (What needs to change):\n"
            summary += f"Current Prediction: {original_pred:.4f}\n\n"
            
            # Compare original vs counterfactuals
            # DiCE stores the original query in test_instance_df
            original_row = dice_exp.cf_examples_list[0].test_instance_df.iloc[0]
            
            for i, (_, row) in enumerate(cf_df.iterrows()):
                summary += f"Scenario {i+1} (Prediction: {row[self.target_name]:.4f}):\n"
                changes = []
                for feat in self.feature_names:
                    # Check for significant difference
                    orig_val = original_row[feat]
                    new_val = row[feat]
                    
                    # For floats, use a tolerance
                    if abs(orig_val - new_val) > 1e-3:
                        changes.append(f"  - Change '{feat}' from {orig_val:.2f} to {new_val:.2f}")
                
                if changes:
                    summary += "\n".join(changes) + "\n"
                else:
                    summary += "  (No significant feature changes found)\n"
                summary += "\n"
                
            return summary
        except Exception as e:
            return f"Error formatting DiCE explanation: {str(e)}"