# Deliverables
1 • Submit jupyter notebooks for Model creation/experimentation.
2 • Python files for API
3 • Model pickle file(Final Model)
### 4. A small write-up regarding how you solved this problem
# Approach
- Performed EDA to understand distributions, correlations, and outliers.
- Imputed missing values using median strategy.
- Treated outliers using IQR clipping.
- Encoded categorical variables and engineered age bins.
- Split data into 70% training and 30% testing.
- Trained a Decision Tree with class balancing and tuned hyperparameters.
- Evaluated using F1 score, confusion matrix, and classification report.
- Saved the final model and feature order for deployment.

# Deployment
- Built a Flask API to serve predictions.

# Outcome
The model successfully identifies high-risk patients with strong confidence


# Testing Using Postman:

# Case 1:
curl --location 'http://localhost:5000/predict' \
--header 'Content-Type: application/json' \
--data '{"features": [1, 61, 3, 1, 30, 0, 0, 1, 0, 225, 150, 95, 28.58, 65, 103]}'

Output:
{
    "Confidence": 0.798,
    "HeartAttackRisk": 1
}


# Case 2:
curl --location 'http://localhost:5000/predict' \
--header 'Content-Type: application/json' \
--data '{"features": [1, 48,1,1,20,0,0,0,0,245,127.5,80,25.34,75,70]}'

Output:
{
    "Confidence": 0.771,
    "HeartAttackRisk": 0
}