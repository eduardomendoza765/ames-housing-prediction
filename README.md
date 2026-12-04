# ames-housing-prediction
# Predicting Housing Prices in Ames, Iowa

## 1. Research Question

Can we predict the sale price of residential houses in Ames, Iowa, using property characteristics available before the house is sold? The goal of this project is to develop predictive models that estimate residential property values based on characteristics such as square footage, number of bedrooms, overall quality, and year built.

## 2. Dataset

This project uses the Ames Housing Dataset, which contains information about residential property sales in Ames, Iowa.

**Dataset source:** [OpenIntro - Ames Housing Dataset](https://www.openintro.org/data/csv/ames.csv)

The dataset contains 2,930 observations and 82 variables describing individual properties. The outcome variable will be `SalePrice`, which represents the actual sale price of each house.

Predictors are:
 'area',
 'MS.SubClass',
 'MS.Zoning',
 'Lot.Frontage',
 'Lot.Area',
 'Street',
 'Alley',
 'Lot.Shape',
 'Land.Contour',
 'Utilities',
 'Lot.Config',
 'Land.Slope',
 'Neighborhood',
 'Condition.1',
 'Condition.2',
 'Bldg.Type',
 'House.Style',
 'Overall.Qual',
 'Overall.Cond',
 'Year.Built',
 'Year.Remod.Add',
 'Roof.Style',
 'Roof.Matl',
 'Exterior.1st',
 'Exterior.2nd',
 'Mas.Vnr.Type',
 'Mas.Vnr.Area',
 'Exter.Qual',
 'Exter.Cond',
 'Foundation',
 'Bsmt.Qual',
 'Bsmt.Cond',
 'Bsmt.Exposure',
 'BsmtFin.Type.1',
 'BsmtFin.SF.1',
 'BsmtFin.Type.2',
 'BsmtFin.SF.2',
 'Bsmt.Unf.SF',
 'Total.Bsmt.SF',
 'Heating',
 'Heating.QC',
 'Central.Air',
 'Electrical',
 'X1st.Flr.SF',
 'X2nd.Flr.SF',
 'Low.Qual.Fin.SF',
 'Bsmt.Full.Bath',
 'Bsmt.Half.Bath',
 'Full.Bath',
 'Half.Bath',
 'Bedroom.AbvGr',
 'Kitchen.AbvGr',
 'Kitchen.Qual',
 'TotRms.AbvGrd',
 'Functional',
 'Fireplaces',
 'Fireplace.Qu',
 'Garage.Type',
 'Garage.Yr.Blt',
 'Garage.Finish',
 'Garage.Cars',
 'Garage.Area',
 'Garage.Qual',
 'Garage.Cond',
 'Paved.Drive',
 'Wood.Deck.SF',
 'Open.Porch.SF',
 'Enclosed.Porch',
 'X3Ssn.Porch',
 'Screen.Porch',
 'Pool.Area',
 'Pool.QC',
 'Fence',
 'Misc.Feature',
 'Misc.Val'

## 3. Prediction Target and Timing

The model will predict the sale price of a residential property before the property is sold. Only information that would reasonably be available before the sale will be used as predictors. The actual sale price will be excluded from the predictors because it is the outcome being predicted.

## 4. Modeling Approach

Two regression models will be fitted and compared:

**Baseline Model: Linear Regression**

A linear regression model will serve as the baseline. It will estimate the relationship between property characteristics and sale prices.

**More Complex Model: Random Forest Regression**

A random forest regression model will be used as a more flexible alternative. It can capture nonlinear relationships and interactions between property characteristics.

Both models will use the same training and test datasets for a fair comparison.

## 5. Training and Evaluation

The dataset will be divided into training and test sets. The test set will be reserved before exploratory analysis that informs model selection. Cross-validation will be performed within the training data to evaluate model performance and guide model selection. Any preprocessing steps, including missing-value imputation and categorical variable encoding, will be performed within the training folds to prevent data leakage.

The models will be evaluated using:

- **RMSE (Root Mean Squared Error):** Measures the typical magnitude of prediction errors, penalizing larger errors more heavily.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between predicted and actual sale prices.
- **R-squared:** Measures the proportion of variation in sale prices explained by the model.

Both models will be evaluated using the same metrics and final test set.

## 6. Limitations

Potential limitations include:

- The dataset represents houses sold in Ames, Iowa, so results may not generalize to other housing markets.
- Housing prices are influenced by economic conditions and other factors that may not be included in the dataset.
- The dataset contains historical sales, so its predictions may not accurately reflect current housing prices.
- Some property characteristics may have nonlinear relationships with sale prices that are difficult to capture with simpler models.

## 7. Project Goals

The primary goals are to:

1. Explore relationships between property characteristics and sale prices.
2. Develop a baseline linear regression model.
3. Develop a more complex random forest regression model.
4. Compare the predictive performance of both models.
5. Identify which property characteristics are most useful for predicting housing prices.

## Project Structure

data/: Contains the Ames housing dataset.
notebooks/: Contains the data exploration and modeling notebooks.
src/: Contains shared preprocessing code.
requirements.txt: Lists the Python dependencies.

Run the notebooks in this order:
01_data_exploration.ipynb
02_linear_regression.ipynb
03_random_forest.ipynb

## Dependencies

The project uses Python and the following main libraries:
pandas, numpy, matplotlib, seaborn, scikit-learn, jupyter
Install dependencies with: pip install -r requirements.txt

## Environment

Python: 3.14.10
Development environment: VS Code and Jupyter Notebook

## Reproducibility

Both modeling notebooks use the same 80/20 training/test split
Random seed: 42
Cross-validation: 5-fold

The preprocessing steps are included inside each model pipeline to prevent data leakage.

## Model Settings

# Linear Regression

Model: LinearRegression()
Preprocessing: Shared preprocessing pipeline from src/preprocessing.py

# Random Forest

Model: RandomForestRegressor(random_state=42)
Preprocessing: Shared preprocessing pipeline from src/preprocessing.py