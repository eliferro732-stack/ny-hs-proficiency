# NY High School Proficiency Predictor

CPE 595 Applied Machine Learning course project: Shadman Choudhury, Elijah Ferro, Tracy Chiappari.

New York schools are funded in very different ways, and it is hard to see which areas need the most support. This app uses a neural network trained on 2025 NYSED data to predict each high school's average Regents proficiency from its funding and student population. It ranks every NYC district and county by predicted proficiency, shows which schools score below what the model expects, and lets you change a school's numbers to see how the prediction moves.

## Files

| File | What it is |
|---|---|
| `prof_avg_model.ipynb` | Data, the four training rounds, test results, charts, and saves the model |
| `app.py` | The Streamlit app |
| `model.pkl` | The trained model saved by the notebook |
| `ny_highschools_2025_merged.csv` | NYSED graduation, Regents and per-pupil spending data, one row per high school |
| `data_dictionary.csv` | What each column means |
| `requirements.txt` | Libraries |

## Setup

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. To retrain, run all cells of `prof_avg_model.ipynb`; it writes a new `model.pkl`. If you retrain with a different scikit-learn version, change the version in `requirements.txt` to match.

## Using the app

- **Areas:** every NYC district and county, sorted by lowest predicted proficiency, lowest actual proficiency, or furthest below prediction. Filter to NYC or the rest of the state.
- **Schools:** pick an area to see each school's actual and predicted score. A negative gap means the school scores below what the model expects for its students and funding.
- **What if:** pick a school and change its spending, % economically disadvantaged, % English language learners and % students with disabilities to see the new prediction. The school's other 23 features stay at their real values.

## Model

- Target: `prof_avg`, the average % of the 2021 cohort proficient on the five Regents exams.
- Features: per-pupil spending, district spending, federal share, spending change, school size, student population percentages, NYC flag and Need/Resource Capacity category (27 in total).
- Data: the 1,225 `model_ready` schools, minus 49 schools where more than half of students have no Regents score (consortium and international schools), so 1,176 schools.
- Training: linear model, then one hidden layer with plain gradient descent, then Adam with mini-batches, then L2 and early stopping with the width chosen by 5-fold cross validation (scikit-learn `MLPRegressor`).
- Result on the test set: RMSE 9.7 points, R^2 0.70 (predicting the mean: MSE 320.7).
- Funding check: 5-fold cross validation gives R^2 0.746 with the five funding columns and 0.737 without them. The difference is within the spread between folds, so per-pupil spending adds no measurable predictive power once the student population is known.
- One year only: the data is the 2021 cohort. Earlier cohorts were left out because pandemic-era Regents cancellations (2020 to early 2022) make their proficiency rates not comparable.

The model finds patterns, not causes. In this data, higher spending goes with slightly lower scores (r = -0.16), because high-need schools receive more money.

## AI tools used

We used Claude (Anthropic) while building the project: to help refine the model's features and data filtering, write and debug the Streamlit app, and draft this README. All results were run and checked by the team.
