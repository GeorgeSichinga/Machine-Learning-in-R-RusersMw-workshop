# Machine Learning in R: R Users Malawi workshop

The slides and R script from "Machine Learning in R", a one-hour online workshop for R Users Malawi on 22 February 2026. George Sichinga was the facilitator.

## What it covers

- Splitting data into training and test sets, and k-fold cross-validation with `caret::trainControl`
- Linear regression: predicting maize yield from rainfall and fertilizer
- Logistic regression: classifying malaria test results from age and rainfall
- Decision tree (`rpart`) tuned over the complexity parameter, using leave-one-out cross-validation
- Random forest: classifying households as food secure or at risk, with variable importance
- PCA on food security indicators, with a biplot and scree plot (`factoextra`)
- Association rules (Apriori, `arules`) on the crops grown by farm households
- Model evaluation: confusion matrices, RMSE, R-squared and MAE

Each section of the script is labelled with the slide it goes with.

## Data

There are no data files. Every example uses a small dataset typed straight into the script with `data.frame()` or `list()`. The datasets have 7 to 15 rows.

## How to run

You need R. RStudio is optional.

1. Install the packages. The script does this in its first section. It also loads `rpart.plot` and `arulesViz`, which that section does not install, so install them as well:

   ```r
   install.packages(c("caret", "tidymodels", "randomForest", "rpart", "e1071",
                      "xgboost", "arules", "factoextra", "ggplot2", "dplyr",
                      "rpart.plot", "arulesViz"))
   ```

2. Open `ML training R Script RusersMW.R` and run it section by section. The evaluation section at the end uses the logistic regression and random forest models, so run those sections first.

## Files

| File | What it is |
| --- | --- |
| `ML_in_R_RUsersMalawi_George_Sichinga.pdf` | Workshop slides (25 pages) |
| `ML training R Script RusersMW.R` | The workshop R code, with comments, in sections that follow the slides |

The slides also show K-means and hierarchical clustering (slide 19). That example is not in the R script.

## Author

[George Sichinga](https://georgesichinga.github.io)
