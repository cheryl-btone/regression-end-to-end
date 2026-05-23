import yaml
import pandas as pd

from sklearn.linear_model import Ridge, Lasso
from sklearn.utils._testing import ignore_warnings

from src.data_preparation import DataPreparation
from src.model_training import ModelTrainer


@ignore_warnings(category=Warning)
def main():

    # --------------------------------------------------
    # Step 1: Configuration file path
    # --------------------------------------------------
    config_path = "./src/config.yaml"

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # --------------------------------------------------
    # Step 2: Load CSV file into a DataFrame
    # --------------------------------------------------
    df = pd.read_csv(config["file_path"])

    # --------------------------------------------------
    # Step 3: Prepare data
    # --------------------------------------------------
    data_preparation = DataPreparation(config=config)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor
    ) = data_preparation.prepare_data(df)

    # --------------------------------------------------
    # Step 4: Create model trainer
    # --------------------------------------------------
    model_trainer = ModelTrainer(preprocessor)

    # --------------------------------------------------
    # Step 5: Train baseline models
    # --------------------------------------------------
    baseline_results = model_trainer.train_baseline_models(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val
    )

    print("\nBaseline Model Results")
    print(baseline_results)

    # --------------------------------------------------
    # Step 6: Grid Search CV for Ridge Regression
    # --------------------------------------------------
    ridge_grid_search = model_trainer.run_grid_search(
        model_name="Ridge Regression",
        regressor=Ridge(),
        param_grid=config["param_grid"],
        X_train=X_train,
        y_train=y_train,
        cv=config["cv"],
        scoring=config["scoring"]
    )

    # --------------------------------------------------
    # Step 7: Grid Search CV for Lasso Regression
    # --------------------------------------------------
    lasso_grid_search = model_trainer.run_grid_search(
        model_name="Lasso Regression",
        regressor=Lasso(max_iter=10000),
        param_grid=config["param_grid"],
        X_train=X_train,
        y_train=y_train,
        cv=config["cv"],
        scoring=config["scoring"]
    )

    # --------------------------------------------------
    # Step 8: Evaluate best Ridge model on validation set
    # --------------------------------------------------
    best_ridge_model, ridge_val_metrics = model_trainer.evaluate_best_model(
        model_name="Best Ridge Validation",
        grid_search=ridge_grid_search,
        X=X_val,
        y=y_val
    )

    # --------------------------------------------------
    # Step 9: Evaluate best Lasso model on validation set
    # --------------------------------------------------
    best_lasso_model, lasso_val_metrics = model_trainer.evaluate_best_model(
        model_name="Best Lasso Validation",
        grid_search=lasso_grid_search,
        X=X_val,
        y=y_val
    )

    # --------------------------------------------------
    # Step 10: Select final model based on validation R2
    # --------------------------------------------------
    if ridge_val_metrics["R2"] >= lasso_val_metrics["R2"]:
        final_model = best_ridge_model
        final_model_name = "Ridge Regression"
    else:
        final_model = best_lasso_model
        final_model_name = "Lasso Regression"

    print(f"\nSelected Final Model: {final_model_name}")

    # --------------------------------------------------
    # Step 11: Final evaluation on test set
    # --------------------------------------------------
    model_trainer.final_test_evaluation(
        model_name=f"Final {final_model_name} Test",
        model=final_model,
        X_test=X_test,
        y_test=y_test
    )


if __name__ == "__main__":
    main()