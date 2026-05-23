import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)


class ModelTrainer:
    """
    Handles model training, prediction, evaluation, and hyperparameter tuning.
    """

    def __init__(self, preprocessor):
        """
        Stores the preprocessing object used in all model pipelines.
        """

        self.preprocessor = preprocessor

    def train_baseline_models(
        self,
        X_train,
        y_train,
        X_val,
        y_val
    ) -> pd.DataFrame:
        """
        Trains Linear Regression, Ridge Regression, and Lasso Regression.
        """

        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1),
            "Lasso Regression": Lasso(alpha=1, max_iter=10000)
        }

        results = []

        for model_name, regressor in models.items():
            pipeline = self._build_pipeline(regressor)

            pipeline.fit(X_train, y_train)

            y_val_pred = pipeline.predict(X_val)

            metrics = self._evaluate_model(y_val, y_val_pred)

            self._print_metrics(model_name, metrics)

            results.append({
                "Model": model_name,
                **metrics
            })

        results_df = pd.DataFrame(results)

        return results_df

    def run_grid_search(
        self,
        model_name: str,
        regressor,
        param_grid: dict,
        X_train,
        y_train,
        cv: int = 5,
        scoring: str = "r2"
    ):
        """
        Performs Grid Search CV for a model.
        """

        pipeline = self._build_pipeline(regressor)

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        grid_search.fit(X_train, y_train)

        print(f"\nBest {model_name} Parameters:")
        print(grid_search.best_params_)

        print(f"\nBest {model_name} CV Score:")
        print(grid_search.best_score_)

        return grid_search

    def evaluate_best_model(
        self,
        model_name: str,
        grid_search,
        X,
        y
    ):
        """
        Evaluates the best model from GridSearchCV.
        """

        best_model = grid_search.best_estimator_

        y_pred = best_model.predict(X)

        metrics = self._evaluate_model(y, y_pred)

        self._print_metrics(model_name, metrics)

        return best_model, metrics

    def final_test_evaluation(
        self,
        model_name: str,
        model,
        X_test,
        y_test
    ) -> dict:
        """
        Evaluates the final selected model on the test set.
        """

        y_test_pred = model.predict(X_test)

        test_metrics = self._evaluate_model(y_test, y_test_pred)

        self._print_metrics(model_name, test_metrics)

        return test_metrics

    def _build_pipeline(self, regressor) -> Pipeline:
        """
        Builds a modelling pipeline using the preprocessor and regressor.
        """

        pipeline = Pipeline(steps=[
            ("preprocessor", self.preprocessor),
            ("regressor", regressor)
        ])

        return pipeline

    @staticmethod
    def _evaluate_model(y_true, y_pred) -> dict:
        """
        Calculates regression evaluation metrics.
        """

        metrics = {
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mean_squared_error(y_true, y_pred),
            "RMSE": root_mean_squared_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)
        }

        return metrics

    @staticmethod
    def _print_metrics(model_name: str, metrics: dict) -> None:
        """
        Prints model evaluation metrics neatly.
        """

        print(f"\n{model_name} Performance")
        print("-" * 40)

        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}")