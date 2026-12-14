# 🌾 Annam AI

### Intelligent Food Production. Less Waste. More Impact.
🔗 Live demo: https://annam-ai-sadh-app.streamlit.app/
Annam AI is an AI-powered food production intelligence platform designed to help kitchens predict food demand, optimize preparation quantities, and reduce food waste.

## 🎯 Problem

Kitchens often prepare food based on rough estimates, leading to:

- Overproduction and food waste
- Increased operational costs
- Shortages during unexpected demand
- Poor preparation timing
- Lack of data-driven production planning

## 💡 Solution

Annam AI uses machine learning to predict the number of meals required and converts the prediction into an actionable production plan.

## 🤖 AI Core

The system uses a Random Forest Regression model to predict food demand based on:

- Expected customer attendance
- Previous food consumption
- Special events

### AI Pipeline

Historical Data
↓
Random Forest Demand Forecast
↓
Recommended Quantity
↓
Staged Batch Planning
↓
Preparation Timeline
↓
Waste Tracking

## 🚀 Features

- AI-powered meal demand prediction
- South Indian dish-focused planning
- Smart preparation timing
- Initial, reserve, and rapid-response batch planning
- Demand spike analysis
- Ingredient-based dish recommendations
- Food waste logging
- Waste analytics
- Prediction history
- CSV export

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Random Forest Regression

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
