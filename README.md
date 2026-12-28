# 💰 Medical Insurance Cost Prediction

A Streamlit application that estimates medical insurance charges using a Decision Tree Regressor.

## Inputs
- Age
- Gender
- BMI
- Number of children
- Smoking status
- US region

## Model and preprocessing
The trained Decision Tree Regressor expects six features in this order:
`age`, `sex`, `bmi`, `children`, `smoker`, `region`.

The categorical encodings match the LabelEncoder alphabetical mappings used in the training notebook:
- `sex`: female = 0, male = 1
- `smoker`: no = 0, yes = 1
- `region`: northeast = 0, northwest = 1, southeast = 2, southwest = 3

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` — Streamlit user interface
- `decision_tree_regressor.pkl` — trained model
- `insurance.csv` — dataset
- `Insurance_Cost_Prediction.ipynb` — model development notebook
- `requirements.txt` — Python dependencies

## Deployment
Upload the contents of this folder to a GitHub repository, then deploy `app.py` with Streamlit Community Cloud.

## Compatibility
The supplied model was serialized with scikit-learn 1.7.2. The requirements file pins that version to reduce model-loading compatibility issues. Select Python 3.13 or another Python version supported by that scikit-learn release in Streamlit app settings.
