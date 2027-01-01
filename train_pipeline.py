import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
 
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
 
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
 
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
 
 
DATA_PATH = "data/customer_data.csv"
 
BEST_MODEL_PATH = "models/best_model.pkl"
METRICS_PATH = "reports/model_comparison.json"
REPORT_PATH = "reports/final_model_report.txt"
CONFUSION_MATRIX_PATH = "reports/figures/best_model_confusion_matrix.png"
 
 
def load_data(file_path):
    """
    Load the dataset from a CSV file.
    """
    print("Step 1: Loading dataset...")
 
    df = pd.read_csv(file_path)
 
    print("Dataset loaded successfully.")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
 
    return df
 
 
def inspect_data(df):
    """
    Display basic dataset information.
    """
    print("\n--- Dataset Preview ---")
    print(df.head())
 
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
 
    print("\n--- Target Distribution ---")
    print(df["purchased"].value_counts())
 
    print("\n--- Data Types ---")
    print(df.dtypes)
 
 
def engineer_features(df):
    """
    Create additional useful features from existing columns.
    """
    print("\nStep 2: Engineering features...")
 
    engineered_df = df.copy()
 
    engineered_df["engagement_score"] = (
        engineered_df["website_visits"] * engineered_df["time_on_site"]
    )
 
    engineered_df["pages_per_visit"] = (
        engineered_df["pages_viewed"] / engineered_df["website_visits"]
    )
 
    engineered_df["marketing_engagement"] = (
        engineered_df["clicked_ad"] + engineered_df["email_opened"]
    )
 
    engineered_df["cart_value_signal"] = (
        engineered_df["cart_items"] * engineered_df["discount_offered"]
    )
 
    engineered_df["high_income"] = (
        engineered_df["income"] >= 70000
    ).astype(int)
 
    print("New features added:")
    print("- engagement_score")
    print("- pages_per_visit")
    print("- marketing_engagement")
    print("- cart_value_signal")
    print("- high_income")
 
    return engineered_df
 
 
def prepare_features_and_target(df):
    """
    Separate feature columns and target column.
    """
    print("\nStep 3: Preparing features and target...")
 
    target_column = "purchased"
 
    drop_columns = ["customer_id", target_column]
 
    X = df.drop(columns=drop_columns)
    y = df[target_column]
 
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
 
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    print(f"Target column: {target_column}")
 
    return X, y, numeric_features, categorical_features
 
 
def split_data(X, y):
    """
    Split data into training and testing sets.
    """
    print("\nStep 4: Splitting data...")
 
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )
 
    print(f"Training rows: {X_train.shape[0]}")
    print(f"Testing rows: {X_test.shape[0]}")
 
    return X_train, X_test, y_train, y_test
 
 
def build_preprocessor(numeric_features, categorical_features):
    """
    Build preprocessing steps for numeric and categorical features.
    """
    print("\nStep 5: Building preprocessing pipeline...")
 
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
 
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
 
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )
 
    print("Preprocessing pipeline created.")
 
    return preprocessor
 
 
def get_model_configs():
    """
    Define models and hyperparameter grids.
    """
    print("\nStep 6: Defining models and hyperparameters...")
 
    model_configs = {
        "logistic_regression": {
            "model": LogisticRegression(max_iter=1000),
            "params": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__solver": ["liblinear"],
            },
        },
        "decision_tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "params": {
                "classifier__max_depth": [2, 3, 4, 5, None],
                "classifier__min_samples_split": [2, 4, 6],
            },
        },
        "random_forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "classifier__n_estimators": [50, 100, 200],
                "classifier__max_depth": [2, 3, 5, None],
            },
        },
    }
 
    print("Model configurations created.")
 
    return model_configs
 
 
def train_and_tune_models(
    X_train,
    y_train,
    preprocessor,
    model_configs,
):
    """
    Train and tune multiple models using GridSearchCV.
    """
    print("\nStep 7: Training and tuning models...")
 
    trained_models = {}
 
    for model_name, config in model_configs.items():
        print(f"\nTraining model: {model_name}")
 
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", config["model"]),
            ]
        )
 
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            cv=3,
            scoring="f1",
            n_jobs=-1,
        )
 
        grid_search.fit(X_train, y_train)
 
        trained_models[model_name] = grid_search
 
        print(f"Best parameters for {model_name}:")
        print(grid_search.best_params_)
        print(f"Best cross-validation F1 score: {grid_search.best_score_:.3f}")
 
    return trained_models
 
 
def evaluate_models(trained_models, X_test, y_test):
    """
    Evaluate trained models on the test set.
    """
    print("\nStep 8: Evaluating models...")
 
    results = {}
 
    for model_name, grid_search in trained_models.items():
        print(f"\nEvaluating model: {model_name}")
 
        best_pipeline = grid_search.best_estimator_
 
        y_pred = best_pipeline.predict(X_test)
 
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
 
        results[model_name] = {
            "best_params": grid_search.best_params_,
            "cross_validation_f1": grid_search.best_score_,
            "test_accuracy": accuracy,
            "test_precision": precision,
            "test_recall": recall,
            "test_f1": f1,
            "classification_report": classification_report(y_test, y_pred),
        }
 
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"F1 Score: {f1:.3f}")
 
    return results
 
 
def select_best_model(results, trained_models):
    """
    Select the best model based on test F1 score.
    """
    print("\nStep 9: Selecting best model...")
 
    best_model_name = max(
        results,
        key=lambda model_name: results[model_name]["test_f1"],
    )
 
    best_model = trained_models[best_model_name].best_estimator_
    best_score = results[best_model_name]["test_f1"]
 
    print(f"Best model: {best_model_name}")
    print(f"Best test F1 score: {best_score:.3f}")
 
    return best_model_name, best_model
 
 
def save_results(results, output_path):
    """
    Save model comparison results as a JSON file.
    """
    print("\nStep 10: Saving model comparison results...")
 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
 
    serializable_results = {}
 
    for model_name, metrics in results.items():
        serializable_results[model_name] = {
            "best_params": metrics["best_params"],
            "cross_validation_f1": float(metrics["cross_validation_f1"]),
            "test_accuracy": float(metrics["test_accuracy"]),
            "test_precision": float(metrics["test_precision"]),
            "test_recall": float(metrics["test_recall"]),
            "test_f1": float(metrics["test_f1"]),
        }
 
    with open(output_path, "w") as file:
        json.dump(serializable_results, file, indent=4)
 
    print(f"Model comparison saved to: {output_path}")
 
 
def save_final_report(results, best_model_name, output_path):
    """
    Save final model report as a text file.
    """
    print("\nStep 11: Saving final model report...")
 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
 
    with open(output_path, "w") as file:
        file.write("Production-Style ML Pipeline Report\n")
        file.write("===================================\n\n")
 
        file.write("Model Comparison\n")
        file.write("----------------\n")
 
        for model_name, metrics in results.items():
            file.write(f"\nModel: {model_name}\n")
            file.write(f"Best Parameters: {metrics['best_params']}\n")
            file.write(f"Cross-Validation F1: {metrics['cross_validation_f1']:.3f}\n")
            file.write(f"Test Accuracy: {metrics['test_accuracy']:.3f}\n")
            file.write(f"Test Precision: {metrics['test_precision']:.3f}\n")
            file.write(f"Test Recall: {metrics['test_recall']:.3f}\n")
            file.write(f"Test F1: {metrics['test_f1']:.3f}\n")
 
        file.write("\n\nBest Model\n")
        file.write("----------\n")
        file.write(f"Selected Best Model: {best_model_name}\n\n")
 
        file.write("Best Model Classification Report\n")
        file.write("--------------------------------\n")
        file.write(results[best_model_name]["classification_report"])
 
    print(f"Final report saved to: {output_path}")
 
 
def plot_best_model_confusion_matrix(
    best_model,
    X_test,
    y_test,
    output_path,
):
    """
    Save confusion matrix for the best model.
    """
    print("\nStep 12: Creating best model confusion matrix...")
 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
 
    y_pred = best_model.predict(X_test)
 
    cm = confusion_matrix(y_test, y_pred)
 
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Purchased", "Purchased"],
    )
 
    display.plot()
    plt.title("Best Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
 
    print(f"Confusion matrix saved to: {output_path}")
 
 
def save_best_model(best_model, output_path):
    """
    Save the best trained model pipeline.
    """
    print("\nStep 13: Saving best model artifact...")
 
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
 
    joblib.dump(best_model, output_path)
 
    print(f"Best model saved to: {output_path}")
 
 
def main():
    """
    Run the full production-style ML pipeline.
    """
    print("Starting Production-Style ML Pipeline")
    print("=====================================")
 
    df = load_data(DATA_PATH)
 
    inspect_data(df)
 
    engineered_df = engineer_features(df)
 
    X, y, numeric_features, categorical_features = prepare_features_and_target(
        engineered_df
    )
 
    X_train, X_test, y_train, y_test = split_data(X, y)
 
    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
 
    model_configs = get_model_configs()
 
    trained_models = train_and_tune_models(
        X_train=X_train,
        y_train=y_train,
        preprocessor=preprocessor,
        model_configs=model_configs,
    )
 
    results = evaluate_models(
        trained_models=trained_models,
        X_test=X_test,
        y_test=y_test,
    )
 
    best_model_name, best_model = select_best_model(
        results=results,
        trained_models=trained_models,
    )
 
    save_results(results, METRICS_PATH)
 
    save_final_report(
        results=results,
        best_model_name=best_model_name,
        output_path=REPORT_PATH,
    )
 
    plot_best_model_confusion_matrix(
        best_model=best_model,
        X_test=X_test,
        y_test=y_test,
        output_path=CONFUSION_MATRIX_PATH,
    )
 
    save_best_model(best_model, BEST_MODEL_PATH)
 
    print("\nPipeline completed successfully!")
 
 
if __name__ == "__main__":
    main()