import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer


class DataPreparation:
    """
    Handles data cleaning, feature engineering, data splitting,
    and preprocessing setup.
    """

    def __init__(
        self,
        config: dict,
        random_state: int = 42
    ):
        """
        Stores configuration values used for data preparation.

        Args:
            config (dict): Configuration dictionary loaded from config.yaml.
            random_state (int): Random seed for reproducible splitting.
        """

        self.config = config
        self.target_column = config["target_column"]
        self.val_test_size = config["val_test_size"]
        self.val_size = config["val_size"]
        self.random_state = random_state

    def prepare_data(self, df: pd.DataFrame):
        """
        Runs the full data preparation workflow.

        Args:
            df (pd.DataFrame): Raw dataframe loaded from CSV.

        Returns:
            tuple:
                X_train, X_val, X_test,
                y_train, y_val, y_test,
                preprocessor
        """

        df = self._clean_data(df)
        df = self._engineer_features(df)

        X, y = self._split_features_target(df)

        X_train, X_val, X_test, y_train, y_val, y_test = (
            self._split_train_val_test(X, y)
        )

        preprocessor = self._build_preprocessor()

        return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the dataset by removing duplicates, fixing inconsistent values,
        filling missing names, and dropping irrelevant columns.
        """

        df = df.copy()

        df = df.drop_duplicates()

        df["flat_type"] = df["flat_type"].replace("FOUR ROOM", "4 ROOM")

        df["lease_commence_date"] = df["lease_commence_date"].abs()

        df["storey_range"] = df["storey_range"].apply(
            self._convert_storey_range
        )

        df = self._fill_missing_names(df, "town_id", "town_name")
        df = self._fill_missing_names(df, "flatm_id", "flatm_name")

        df = df.drop(columns=[
            "id",
            "town_id",
            "flatm_id",
            "block",
            "street_name"
        ])

        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates new model-ready features.
        """

        df = df.copy()

        df["year_month"] = pd.to_datetime(df["month"], format="%Y-%m")

        df["year"] = df["year_month"].dt.year
        df["month"] = df["year_month"].dt.month

        df = df.drop(columns=["year_month"])

        df["remaining_lease_months"] = df["remaining_lease"].apply(
            self._extract_lease_info
        )

        df = df.drop(columns=["remaining_lease"])

        return df

    def _split_features_target(self, df: pd.DataFrame):
        """
        Splits the dataset into features X and target y.
        """

        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        return X, y

    def _split_train_val_test(self, X: pd.DataFrame, y: pd.Series):
        """
        Splits data into training, validation, and test sets.

        With your config:
            val_test_size = 0.2 means 20% goes to temporary validation/test set.
            val_size = 0.5 means temporary set is split equally into validation and test.

        Final split:
            80% training
            10% validation
            10% test
        """

        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=self.val_test_size,
            random_state=self.random_state
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=self.val_size,
            random_state=self.random_state
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _build_preprocessor(self) -> ColumnTransformer:
        """
        Builds preprocessing pipeline using feature lists from config.yaml.
        """

        numerical_features = self.config["numerical_features"]
        nominal_features = self.config["nominal_features"]
        ordinal_features = self.config["ordinal_features"]
        passthrough_features = self.config["passthrough_features"]
        flat_type_categories = self.config["flat_type_categories"]

        numerical_transformer = Pipeline(steps=[
            ("scaler", StandardScaler())
        ])

        nominal_transformer = Pipeline(steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        ordinal_transformer = Pipeline(steps=[
            ("ordinal", OrdinalEncoder(
                categories=[flat_type_categories],
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, numerical_features),
                ("nom", nominal_transformer, nominal_features),
                ("ord", ordinal_transformer, ordinal_features),
                ("pass", "passthrough", passthrough_features)
            ],
            remainder="drop",
            n_jobs=-1
        )

        return preprocessor

    @staticmethod
    def _convert_storey_range(storey_range: str) -> float:
        """
        Converts a storey range string into its average floor value.

        Example:
            '07 TO 09' -> 8.0
        """

        range_values = storey_range.split(" TO ")

        return (int(range_values[0]) + int(range_values[1])) / 2

    @staticmethod
    def _fill_missing_names(
        df: pd.DataFrame,
        id_column: str,
        name_column: str
    ) -> pd.DataFrame:
        """
        Fills missing name values using ID-name mappings found in the dataset.
        """

        df = df.copy()

        missing_name = df[name_column].isna()

        name_mapping = (
            df[[id_column, name_column]]
            .dropna()
            .drop_duplicates()
            .set_index(id_column)[name_column]
            .to_dict()
        )

        df.loc[missing_name, name_column] = (
            df.loc[missing_name, id_column]
            .map(name_mapping)
        )

        return df

    @staticmethod
    def _extract_lease_info(lease_str: str) -> int | None:
        """
        Converts remaining lease information into total months.

        Examples:
            '70 years 3 months' -> 843
            '85 years' -> 1020
            '67' -> 804
        """

        if pd.isna(lease_str):
            return None

        lease_str = str(lease_str)

        years_match = re.search(r"(\d+)\s*years?", lease_str)
        months_match = re.search(r"(\d+)\s*months?", lease_str)
        number_match = re.match(r"^\d+$", lease_str.strip())

        if years_match:
            years = int(years_match.group(1))
        elif number_match:
            years = int(number_match.group(0))
        else:
            years = 0

        months = int(months_match.group(1)) if months_match else 0

        return years * 12 + months