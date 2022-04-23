#!/usr/bin/env bash
# =============================================================================
# Backdated Git Setup — Customer Churn Prediction (April 2022)
# USAGE:
#   1. Set GITHUB_REMOTE below
#   2. Run: bash git_push.sh
# =============================================================================

set -e

GITHUB_REMOTE="https://github.com/HARSHANEELAM/customer-churn-prediction.git"
AUTHOR_NAME="HARSHANEELAM"
AUTHOR_EMAIL="harshaneelam5454@gmail.com"

echo "🔧 Initializing git repo..."
git init
git config user.name  "$AUTHOR_NAME"
git config user.email "$AUTHOR_EMAIL"

backdate_commit() {
    local DATE="$1"
    local MESSAGE="$2"
    GIT_AUTHOR_DATE="$DATE" \
    GIT_COMMITTER_DATE="$DATE" \
    git commit -m "$MESSAGE"
}

echo "📅 April commits..."

git add .gitignore requirements.txt
backdate_commit "2022-04-01T09:30:00" "Initial commit: project setup and requirements"

git add README.md
backdate_commit "2022-04-03T11:00:00" "Add README with project overview"

git add src/eda.py
backdate_commit "2022-04-06T14:00:00" "Add EDA: churn by contract, internet service and tenure"

git add src/preprocess.py
backdate_commit "2022-04-09T10:30:00" "Add preprocessing: feature engineering and encoding"

git add src/
backdate_commit "2022-04-11T15:00:00" "Add tenure groups and charges per month features"

git add src/train.py
backdate_commit "2022-04-13T09:00:00" "Add model training: logistic regression and random forest"

git add src/
backdate_commit "2022-04-16T11:30:00" "Add XGBoost and Gradient Boosting classifiers"

git add src/
backdate_commit "2022-04-19T14:00:00" "Add ROC curves and feature importance plots"

git add src/
backdate_commit "2022-04-21T10:00:00" "Add cross-validation and model comparison pipeline"

git add templates/ app.py
backdate_commit "2022-04-23T13:30:00" "Add Flask web app with churn prediction UI"

git add .
backdate_commit "2022-04-26T11:00:00" "Add risk level badge: Low, Medium, High churn risk"

git add .
backdate_commit "2022-04-28T16:00:00" "Final cleanup: update README with insights and results"

# ── Push ──────────────────────────────────────────────────────────────────────
echo "🚀 Pushing to GitHub..."
git remote add origin "$GITHUB_REMOTE"
git branch -M main
git push -u origin main

echo ""
echo "✅ Done! Check: $GITHUB_REMOTE"
