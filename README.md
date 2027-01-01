# Production-Style ML Pipeline
 
This project demonstrates a production-style machine learning pipeline using Python and scikit-learn.
 
The pipeline performs feature engineering, trains multiple models, tunes hyperparameters, selects the best model, evaluates performance, and saves the best model artifact.
 
## Project Goal
 
The goal is to predict whether a customer will purchase a product based on customer profile and behavior data.
 
The target variable is:
 
```text
purchased
Where:

0 = customer did not purchase
1 = customer purchased
Models Trained
This project trains and compares:

Logistic Regression

Decision Tree Classifier

Random Forest Classifier


How to Run
Run the training pipeline:

python train_pipeline.py
