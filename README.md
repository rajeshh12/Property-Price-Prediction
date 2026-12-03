# 🏡 **EstateIQ – Intelligent Property Price Prediction**

**EstateIQ** is an ML-powered property valuation application that predicts estimated property listing prices based on location, property characteristics, and building features.

Built using **Python, XGBoost Regression, and Streamlit**, EstateIQ transforms property details into data-driven price estimates through an interactive and user-friendly web application.

Explore properties, enter their details, and discover their estimated market value with the power of Machine Learning.

---

<p align="center">
  <a href="https://property-price-predictions.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/🏡%20Explore%20EstateIQ-Live%20Demo-1496B8?style=for-the-badge&labelColor=102C43" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-EC6B23?style=for-the-badge" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>
 🏠 Landing Page
<p align="center">

<p align="center">
  <img src="https://raw.githubusercontent.com/rajeshh12/Property-Price-Prediction/refs/heads/main/Land%20Page.png" alt="EstateIQ Landing Page" width="850"/>
</p>
</p>

---

## ✨ **Features at a Glance**

- 🏡 **Intelligent Price Prediction** – Estimates property listing prices using a trained XGBoost regression model.
- 📍 **Location-Based Estimation** – Supports multiple cities and localities with dynamic locality selection.
- 🏢 **Detailed Property Inputs** – Considers property type, built-up area, bedrooms, bathrooms, age, and other characteristics.
- 📊 **Data-Driven Predictions** – Uses historical property data to identify patterns and estimate property values.
- 🎨 **Modern User Interface** – Clean, interactive interface with carefully designed layouts.
- 🌗 **Light & Dark Themes** – Switch between light and dark modes.
- 📈 **Project Overview Dashboard** – Displays dataset statistics, project objectives, and ML model information.
- 📋 **Property Summary** – Displays submitted property details alongside the estimated price.
- ⚙️ **Model Information** – Provides technical information about the prediction model.
- 🌐 **Live Deployment** – Accessible directly through a web browser using Streamlit Cloud.

---

## 🖼️ **Application Screenshots**

### 🏡 Property Prediction Page
<p align="center">
  <img src="https://raw.githubusercontent.com/rajeshh12/Property-Price-Prediction/refs/heads/main/Home%20Page.png" alt="Property Prediction Interface" width="850"/>
</p>

### 📊 Project Overview
<p align="center">
  <img src="https://raw.githubusercontent.com/rajeshh12/Property-Price-Prediction/refs/heads/main/project%20Overview.png" alt="Project Overview Dashboard" width="850"/>
</p>

### ⚙️ About the Application
<p align="center">
  <img src="https://github.com/rajeshh12/Property-Price-Prediction/blob/main/About%20Application.png" alt="About Application" width="850"/>
</p>

### 🧪 Test Data Preview

<p align="center">
  <img src="https://raw.githubusercontent.com/rajeshh12/Property-Price-Prediction/refs/heads/main/Test%20Data%20.png" width="95%" alt="Test Dataset Preview"/>
</p>

### 💰 Estimated Property Value
<p align="center">
  <img src="https://raw.githubusercontent.com/rajeshh12/Property-Price-Prediction/refs/heads/main/Estimated%20Value%20.png" alt="Estimated Property Value" width="850"/>
</p>


---

## 🎯 **Project Objective**

The primary objective of EstateIQ is to develop a Machine Learning-based system that estimates property listing prices using important property-related features.

Traditional property valuation often depends on manual comparisons and individual judgment. EstateIQ provides a data-driven approach by analyzing property characteristics and location information to generate estimated listing prices.

**Prediction Target:** `Listed_Price_Lakhs`

---

## 📊 **Dataset Overview**

The project uses a structured property dataset containing residential property information.

| Dataset Information | Details |
|---|---:|
| Total Records | 968 |
| Training Records | 774 |
| Testing Records | 194 |
| Cities | 11 |
| Localities | 174 |
| Model Input Features | 212 |

### Important Input Features

- Area (sq. ft.)
- Bedrooms
- Bathrooms
- Property Age
- Property Floor
- Total Floors
- Parking Spaces
- Distance to City Center
- Distance to Main Road
- Property Type
- City
- Area / Locality
- Property Condition
- Furnished Status

---

## 🤖 **Machine Learning Approach**

EstateIQ uses **XGBoost Regressor**, a gradient-boosted decision-tree algorithm designed for regression problems.

### Model Development Workflow

1. **Data Collection** – Collecting structured property-related data.
2. **Data Preprocessing** – Handling missing values and preparing the dataset.
3. **Exploratory Data Analysis (EDA)** – Understanding feature distributions and relationships.
4. **Feature Engineering** – Encoding categorical variables and preparing model features.
5. **Train-Test Split** – Splitting the dataset into training and testing sets.
6. **Model Training** – Training the XGBoost regression model.
7. **Model Evaluation** – Evaluating performance using regression metrics.
8. **Deployment** – Integrating the trained model into a Streamlit application.

### Selected Model Configuration

| Parameter | Value |
|---|---:|
| Algorithm | XGBoost Regressor |
| Number of Estimators | 700 |
| Maximum Depth | 5 |
| Learning Rate | 0.05 |
| Training Samples | 774 |
| Testing Samples | 194 |

### Model Performance

The selected model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| R² Score | 74.88% |
| MAE | 14.03 |
| RMSE | 37.35 |

**Evaluation Metrics:**

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted prices.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors.
- **R² Score:** Indicates how much variation in the target variable is explained by the model.

---

## 🛠️ **Tech Stack**

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost Regression |
| Data Processing | Pandas, NumPy |
| ML Utilities | Scikit-learn |
| Frontend / UI | Streamlit |
| Model Storage | XGBoost JSON |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git & GitHub |
| Deployment | Streamlit Community Cloud |

---

## 🚀 **How to Run Locally**

Follow these steps to run EstateIQ on your local machine.

**1. Clone the repository**

```bash
git clone https://github.com/rajeshlru/Property-Price-Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Property-Price-Prediction
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

**5. Open the application**

```text
http://localhost:8501
```

---

## 📁 **Project Structure**

```text
Property-Price-Prediction/
│
├── app.py
├── property_price_xgboost.json
├── property_price_xgboost.pkl
├── Processed_data.csv
├── requirements.txt
│
├── Land Page.png
├── Home Page.png
├── project Overview.png
├── Estimated Value .png
├── Test Data .png
├── About Application.png
│
├── PropertyPricePrediction Documentation.pdf 
│
└── README.md
```

---

## 🌐 **Live Application**

Experience Property Price Predictions directly through the deployed application:

<p align="center">
  <a href="https://property-price-predictions.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20LAUNCH%20ESTATEIQ-Visit%20Live%20Application-1496B8?style=for-the-badge&labelColor=102C43" alt="Launch Property Price Prediction"/>
  </a>
</p>

🔗 **Live Demo:** https://property-price-predictions.streamlit.app/

---

## 🔮 **Future Enhancements**

- Integration of larger and more diverse real-estate datasets.
- Experimentation with advanced ensemble regression techniques.
- Improved prediction accuracy through hyperparameter optimization.
- Integration of interactive property market analytics.
- Expansion to additional cities and localities.


---

## ⭐ **Support**

If you find EstateIQ interesting, consider giving this repository a ⭐ on GitHub.

Your support motivates further development and exploration of Machine Learning applications!

---

<p align="center">
  <b>🏡 EstateIQ – Turning Property Data into Intelligent Price Estimates.</b>
  <br/>
  <i>Powered by Machine Learning. Built for Smarter Property Insights.</i>
</p>
