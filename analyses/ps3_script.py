# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dask_ml.preprocessing import Categorizer
from glum import GeneralizedLinearRegressor, TweedieDistribution
from lightgbm import LGBMRegressor, plot_metric
from sklearn.compose import ColumnTransformer
from sklearn.metrics import auc
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.base import clone

from ps3.data import create_sample_split, load_transform

# %%
# load data
df = load_transform()

# %%
# Train benchmark tweedie model. This is entirely based on the glum tutorial.
weight = df["Exposure"].values
df["PurePremium"] = df["ClaimAmountCut"] / df["Exposure"]
y = df["PurePremium"]
# TODO: Why do you think, we divide by exposure here to arrive at our outcome variable?
# this puts policies of different durations on the same scale, e.g., $300 in claims over
# half a year gives 300/0.5 = 600$ per year.

# TODO: use your create_sample_split function here
df = create_sample_split(df, "IDpol", training_frac=0.8)
train = np.where(df["sample"] == "train")
test = np.where(df["sample"] == "test")
df_train = df.iloc[train].copy()
df_test = df.iloc[test].copy()

categoricals = ["VehBrand", "VehGas", "Region",
                "Area", "DrivAge", "VehAge", "VehPower"]

predictors = categoricals + ["BonusMalus", "Density"]
glm_categorizer = Categorizer(columns=categoricals)

X_train_t = glm_categorizer.fit_transform(df[predictors].iloc[train])
X_test_t = glm_categorizer.transform(df[predictors].iloc[test])
y_train_t, y_test_t = y.iloc[train], y.iloc[test]
w_train_t, w_test_t = weight[train], weight[test]

TweedieDist = TweedieDistribution(1.5)
t_glm1 = GeneralizedLinearRegressor(
    family=TweedieDist, l1_ratio=1, fit_intercept=True)
t_glm1.fit(X_train_t, y_train_t, sample_weight=w_train_t)


pd.DataFrame(
    {"coefficient": np.concatenate(([t_glm1.intercept_], t_glm1.coef_))},
    index=["intercept"] + t_glm1.feature_names_,
).T

df_test["pp_t_glm1"] = t_glm1.predict(X_test_t)
df_train["pp_t_glm1"] = t_glm1.predict(X_train_t)

print(
    "training loss t_glm1:  {}".format(
        TweedieDist.deviance(
            y_train_t, df_train["pp_t_glm1"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm1:  {}".format(
        TweedieDist.deviance(
            y_test_t, df_test["pp_t_glm1"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * t_glm1.predict(X_test_t)),
    )
)
# %%
# TODO: Let's add splines for BonusMalus and Density and use a Pipeline.
# Steps:
# 1. Define a Pipeline which chains a StandardScaler and SplineTransformer.
#    Choose knots="quantile" for the SplineTransformer and make sure, we
#    are only including one intercept in the final GLM.
# 2. Put the transforms together into a ColumnTransformer. Here we use OneHotEncoder for the categoricals.
# 3. Chain the transforms together with the GLM in a Pipeline.

# Let's put together a pipeline
numeric_cols = ["BonusMalus", "Density"]
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                steps=[
                    ("scale", StandardScaler()),
                    ("spline", SplineTransformer(
                        knots="quantile", include_bias=False)),
                ]
            ),
            numeric_cols,
        ),
        ("cat", OneHotEncoder(sparse_output=False, drop="first"), categoricals),
    ]
)
preprocessor.set_output(transform="pandas")
model_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        (
            "estimate",
            GeneralizedLinearRegressor(
                family=TweedieDist,
                l1_ratio=1,
                fit_intercept=True,
            ),
        ),
    ]
)

# let's have a look at the pipeline
model_pipeline

# let's check that the transforms worked
model_pipeline[:-1].fit_transform(df_train)

model_pipeline.fit(df_train, y_train_t, estimate__sample_weight=w_train_t)

pd.DataFrame(
    {
        "coefficient": np.concatenate(
            ([model_pipeline[-1].intercept_], model_pipeline[-1].coef_)
        )
    },
    index=["intercept"] + model_pipeline[-1].feature_names_,
).T

df_test["pp_t_glm2"] = model_pipeline.predict(df_test)
df_train["pp_t_glm2"] = model_pipeline.predict(df_train)

print(
    "training loss t_glm2:  {}".format(
        TweedieDist.deviance(
            y_train_t, df_train["pp_t_glm2"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm2:  {}".format(
        TweedieDist.deviance(
            y_test_t, df_test["pp_t_glm2"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_glm2"]),
    )
)

# RESULT:
# spline model lowered deviance on both sets, but improvement was larger on the training set.
# How to check for overfitting?
# The test loss matters most for this comparison. Both models were evaluated on the same held-out
# policies, and the spline model scored slightly better. The gap between training and test loss
# widened from 1.06 to 1.22 because training loss improved more. That alone doesn’t establish
# overfitting. A clearer sign would be training loss going down while test loss goes up.
# ANOTHER WAY: Use cross-validation within the training set. For each fold, fit the whole
# pipeline on some of the training rows and score it on the rows held out for that fold.
# Compare the benchmark and spline models on the same folds. If adding flexibility consistently
# lowers the fitting loss but raises the validation loss, that’s evidence of overfitting.
# If you use cross-validation to choose the number of knots, keep the original test set for
# the final evaluation.

# %%
# TODO: Let's use a GBM instead as an estimator.
# Steps
# 1: Define the modelling pipeline. Tip: This can simply be a LGBMRegressor based on X_train_t from before.
# 2. Make sure we are choosing the correct objective for our estimator.

model_pipeline = Pipeline(
    steps=[
        (
            "estimate",
            LGBMRegressor(
                objective="tweedie",
                tweedie_variance_power=1.5,
            ),
        ),
    ]
)

model_pipeline.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)
df_test["pp_t_lgbm"] = model_pipeline.predict(X_test_t)
df_train["pp_t_lgbm"] = model_pipeline.predict(X_train_t)
print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(
            y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(
            y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

# LightGBM has the best test score so far, improving on the spline GLM by about 0.45 points.
# Its training score improved by much more, about 8.22 points. That tells you the trees gained
# much more on the policies they learned from than on held-out policies. The wider gap is a
# reason to check how much model complexity helps, but the test improvement shows that some of
# the gain carried over.

# %%
# TODO: Let's tune the LGBM to reduce overfitting.
# Steps:
# 1. Define a `GridSearchCV` object with our lgbm pipeline/estimator. Tip: Parameters for a specific step of the pipeline
# can be passed by <step_name>__param.

# Note: Typically we tune many more parameters and larger grids,
# but to save compute time here, we focus on getting the learning rate
# and the number of estimators somewhat aligned -> tune learning_rate and n_estimators
cv = GridSearchCV(
    estimator=model_pipeline,
    param_grid={
        "estimate__learning_rate": [0.03, 0.1],
        "estimate__n_estimators": [50, 100, 200],
    },
    cv=3,
)
cv.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)

df_test["pp_t_lgbm"] = cv.best_estimator_.predict(X_test_t)
df_train["pp_t_lgbm"] = cv.best_estimator_.predict(X_train_t)

print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(
            y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(
            y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_lgbm"]),
    )
)

best_params = cv.best_params_

print("Best LightGBM settings")
print(f"  Learning rate: {best_params['estimate__learning_rate']}")
print(f"  Number of trees: {best_params['estimate__n_estimators']}")

# OUTPUT:
# tuned model fits training data less closely but scores 0.53 points better on held-out policies.
# that's the pattern we want to see: tuning reduces overfitting and improves generalization.
# fewer trees are better for this split.
# The tuned model predicted €8.77 million in total test claims versus €9.78 million observed, an
# underestimate of about 10.3%. Tweedie deviance scores predictions policy by policy, so a model
# can improve on that measure while getting the portfolio total further from the observed amount.

# %%
# Task 6: Optional: Train a LGBM frequency and severity model and compare the fit relative to the other models.

# Step 1: LGBM frequency model

frequency_train = df_train["ClaimNb"] / df_train["Exposure"]

frequency_pipeline = Pipeline(
    steps=[
        ("estimate", LGBMRegressor(objective="poisson")),
    ]
)

frequency_pipeline.fit(X_train_t, frequency_train,
                       estimate__sample_weight=w_train_t)

df_test["freq_lgbm"] = frequency_pipeline.predict(X_test_t)
df_train["freq_lgbm"] = frequency_pipeline.predict(X_train_t)

# Step 2: LGBM severity model
has_claim = (df_train["ClaimNb"] > 0) & (df_train["ClaimAmountCut"] > 0)
claim_count = df_train.loc[has_claim, "ClaimNb"]
severity_train = df_train.loc[has_claim, "ClaimAmountCut"] / claim_count

severity_pipeline = Pipeline(
    steps=[
        ("estimate", LGBMRegressor(objective="gamma")),
    ]
)

severity_pipeline.fit(
    X_train_t.loc[has_claim], severity_train, estimate__sample_weight=claim_count)

df_test["sev_lgbm"] = severity_pipeline.predict(X_test_t)
df_train["sev_lgbm"] = severity_pipeline.predict(X_train_t)

# Step 3: Compare the fit of the frequency and severity models to the other models
df_train["pp_t_freq_sev"] = df_train["freq_lgbm"] * df_train["sev_lgbm"]
df_test["pp_t_freq_sev"] = df_test["freq_lgbm"] * df_test["sev_lgbm"]

print(
    "Training loss (frequency × severity): {:.3f}".format(
        TweedieDist.deviance(
            y_train_t, df_train["pp_t_freq_sev"], sample_weight=w_train_t
        )
        / np.sum(w_train_t)
    )
)

print(
    "Testing loss (frequency × severity): {:.3f}".format(
        TweedieDist.deviance(
            y_test_t, df_test["pp_t_freq_sev"], sample_weight=w_test_t
        )
        / np.sum(w_test_t)
    )
)

print(
    "Total test claims (frequency × severity): observed = {:,.2f}, "
    "predicted = {:,.2f}".format(
        df_test["ClaimAmountCut"].sum(),
        (df_test["Exposure"] * df_test["pp_t_freq_sev"]).sum(),
    )
)


freq_sev_train_loss = TweedieDist.deviance(
    y_train_t, df_train["pp_t_freq_sev"], sample_weight=w_train_t
) / w_train_t.sum()

freq_sev_test_loss = TweedieDist.deviance(
    y_test_t, df_test["pp_t_freq_sev"], sample_weight=w_test_t
) / w_test_t.sum()

print(f"Frequency × severity training deviance: {freq_sev_train_loss:.3f}")
print(f"Frequency × severity test deviance: {freq_sev_test_loss:.3f}")

# OUTPUT:
# frequency × severity model had the lowest test deviance on this split, improving on the
# tuned direct model by 0.137 points. It also underestimated total test claims by 14.4%,
# compared with 10.3% for the tuned direct model. So it scored slightly better when comparing
# predictions policy by policy, while its portfolio total was farther from the observed total.

# %%
# Let's compare the sorting of the pure premium predictions


# Source: https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html
def lorenz_curve(y_true, y_pred, exposure):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    exposure = np.asarray(exposure)

    # order samples by increasing predicted risk:
    ranking = np.argsort(y_pred)
    ranked_exposure = exposure[ranking]
    ranked_pure_premium = y_true[ranking]
    cumulated_claim_amount = np.cumsum(ranked_pure_premium * ranked_exposure)
    cumulated_claim_amount /= cumulated_claim_amount[-1]
    cumulated_samples = np.linspace(0, 1, len(cumulated_claim_amount))
    return cumulated_samples, cumulated_claim_amount


fig, ax = plt.subplots(figsize=(8, 8))

for label, y_pred in [
    ("LGBM", df_test["pp_t_lgbm"]),
    ("GLM Benchmark", df_test["pp_t_glm1"]),
    ("GLM Splines", df_test["pp_t_glm2"]),
    ("LGBM Frequency × Severity", df_test["pp_t_freq_sev"]),
]:
    ordered_samples, cum_claims = lorenz_curve(
        df_test["PurePremium"], y_pred, df_test["Exposure"]
    )
    gini = 1 - 2 * auc(ordered_samples, cum_claims)
    label += f" (Gini index: {gini: .3f})"
    ax.plot(ordered_samples, cum_claims, linestyle="-", label=label)

# Oracle model: y_pred == y_test
ordered_samples, cum_claims = lorenz_curve(
    df_test["PurePremium"], df_test["PurePremium"], df_test["Exposure"]
)
gini = 1 - 2 * auc(ordered_samples, cum_claims)
label = f"Oracle (Gini index: {gini: .3f})"
ax.plot(ordered_samples, cum_claims, linestyle="-.", color="gray", label=label)

# Random baseline
ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Random baseline")
ax.set(
    title="Lorenz Curves",
    xlabel="Fraction of policyholders\n(ordered by model from safest to riskiest)",
    ylabel="Fraction of total claim amount",
)
ax.legend(loc="upper left")
plt.plot()

# %%

###############################################################################################
########                              PROBLEM SET 4                               #############
###############################################################################################

# %%
###############################################################################################
########                              QUESTION 1                                  #############
###############################################################################################

# Constrained LGBM Model; Monotonicity

# Step 1: create a plot of average claims per BonusMalus group,
# make sure to weigh them by exposure.
bonus_malus_avg = df.groupby("BonusMalus", as_index=False).agg(
    total_claim_amount=("ClaimAmountCut", "sum"),
    total_exposure=("Exposure", "sum"),
)

bonus_malus_avg["claim_cost_per_exposure"] = (
    bonus_malus_avg["total_claim_amount"] / bonus_malus_avg["total_exposure"]
)

print(bonus_malus_avg.head())

ax = bonus_malus_avg.plot(
    x="BonusMalus",
    y="claim_cost_per_exposure",
    marker="o",
    legend=False,
)

ax.set_xlabel("BonusMalus score")
ax.set_ylabel("Claim cost per unit of exposure")
plt.show()

# FINDING:
# Observed claim costs fluctuate substantially at higher BonusMalus scores.
# Without a monotonicity constraint, LightGBM could learn local decreases
# and predict a lower claim cost for a worse BonusMalus score when all other
# features are held fixed. An increasing constraint allows the prediction to
# rise or stay the same as the score increases. Contradicting the expected
# relationship.

# %%
# Step 2: create a new model pipeline OR estimator called constrained_lgbm.
# a) introduce monotonicity constraints for the BonusMalus
assert "BonusMalus" in X_train_t.columns

monotone_constraints = [
    1 if column == "BonusMalus" else 0
    for column in X_train_t.columns
]

cv_constrained = clone(cv).set_params(
    estimator__estimate__monotone_constraints=monotone_constraints
)

# Fit the constrained LightGBM using 3-fold CV

cv_constrained.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)

print("Best parameters:", cv_constrained.best_params_)
print("Best CV score:", cv_constrained.best_score_)
print(cv_constrained.best_estimator_)

# %%
# Step 3: Cross-validate and predict using the best estimator.
# Save the predictions in the column pp_t_lgbm_constrained
constrained_lgbm = cv_constrained.best_estimator_

df_test["pp_t_lgbm_constrained"] = constrained_lgbm.predict(X_test_t)
df_train["pp_t_lgbm_constrained"] = constrained_lgbm.predict(X_train_t)

# %%
###############################################################################################
########                              QUESTION 2                                  #############
###############################################################################################
# Refit the best constrained LightGBM and record its loss after each tree.
learning_curve_model = clone(constrained_lgbm.named_steps["estimate"])

learning_curve_model.fit(
    X_train_t,
    y_train_t,
    sample_weight=w_train_t,
    eval_set=[(X_train_t, y_train_t), (X_test_t, y_test_t)],
    eval_names=["Train", "Test"],
    eval_sample_weight=[w_train_t, w_test_t],
    eval_metric="tweedie",
)

plot_metric(
    learning_curve_model,
    metric="tweedie",
    title="Constrained LightGBM learning curve",
    xlabel="Boosting iteration",
    ylabel="Exposure-weighted Tweedie loss",
)
plt.show()

# the curve suggests mild overfitting at 200 trees; training loss keeps falling throughout,
# whilst test Tweedie loss drops at first, reaches a shallow min around 90-100 trees, and then
# rises slightly. Beyond this point, extra trees improve the fit on the training data but not the
# test data. Thus, 200 trees appears to be more than needed for this learning rate.
# The original cross-validation selected 200 using \(R^2\), while the plot measures exposure-weighted
# Tweedie loss. To check whether fewer trees are better for this metric, compare tree counts around
# 100 using cross-validation scored by exposure-weighted Tweedie loss.

# %%
