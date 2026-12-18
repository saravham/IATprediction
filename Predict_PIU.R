################################################################################
#   Early Childhood models: LASSO, Ridge, Elastic Net and Gradient Boosting    #
#                                                                              #
#                               IAT INTERNET                                   #
#                                                                              #
#   Created by: Sara van Ham, May 2026                                         #
################################################################################


# Load packages and prep data ---------------------------------------------

# Load packages
library(tidymodels)
library(xgboost)
library(glmnet)
library(ranger)
library(haven)
library(readr)
library(vip)
library(finetune)
library(ggplot2)


# If packages don't work
.libPaths("./R packages")


# Load and prep internet data
## Create categorical var for stratification
## Filter non-missing IAT internet
## Remove gaming vars
data_int <- read_sav("./Final_Data_AllPredictors_NoImp2.sav")

data_int <- data_int %>%
  filter(GR1203 == 1) %>%
  filter(!is.na(Sum_IAT_internet)) %>% 
  mutate(pct_miss_EC = rowMeans(is.na(across(GENDER:Temperament_EC))),
         pct_miss_LC = rowMeans(is.na(across(c(GENDER,ETHNC_MIG,EDUCM_R,EDUCP_R,INCOME9_R:sum_selfesteem))))) %>%
  filter(pct_miss_EC <= 0.50 & pct_miss_LC <= 0.50) %>%
  mutate(strat_IAT_internet = factor(ntile(Sum_IAT_internet,3))) %>% # stratify by people outcome > 20: if_else(Sum_IAT_internet > 20, 1, 0)
  select(-Sum_IAT_gaming,-gamer, -GR1203, -pct_miss_EC, -pct_miss_LC) 

# Identify categorical variables and change to factors
cat_vars_int <- c(
  "GENDER",
  "ETHNC_MIG",
  "MAR_DICH5",
  "INCOME5_R",
  "EDUCM_R",
  "EDUCP_R",
  "Own_TV_5",
  "Game_computer_5",
  "Own_gamecomp_5",
  "INCOME9_R",
  "FinancialDiff_9y_R",
  "Own_TV_9",
  "Own_computer_9",
  "Victim_8y",
  "Bully_8y",
  "strat_IAT_internet",
  "sports1_child_q1.05y",
  "sports2_child_q1.05y",
  "sports3_child_q1.05y",
  "sp1days_child_q1.05y",
  "sp1min_child_q1.05y",
  "sp2days_child_q1.05y",
  "sp2min_child_q1.05y",
  "sp3days_child_q1.05y",
  "sp3min_child_q1.05y",
  "Freq_play_weekdays_5",
  "Freq_play_weekend_5",
  "Dur_play_weekdays_morn_5",
  "Dur_play_weekend_morn_5",
  "Dur_play_weekdays_aft_5",
  "Dur_play_weekend_aft_5",
  "Dur_play_weekdays_eve_5",
  "Dur_play_weekend_eve_5",
  "Freq_TV_weekdays_5",
  "Freq_TV_weekend_5",
  "Dur_TV_week_morn_5",
  "Dur_TV_weeknd_morn_5",
  "Dur_TV_week_after_5",
  "Dur_TV_weeknd_after_5",
  "Dur_TV_week_eve_5",
  "Dur_TV_weeknd_eve_5",
  "Freq_game_week_5",
  "Freq_game_weeknd_5",
  "Dur_game_week_morn_5",
  "Dur_game_weeknd_morn_5",
  "Dur_game_week_aft_5",
  "Dur_game_weeknd_aft_5",
  "Dur_game_week_eve_5",
  "Dur_game_weeknd_eve_5",
  "Dur_sports_weekly_9",
  "Freq_play_9",
  "Dur_play_daily_9",
  "Freq_TV_week_9",
  "Freq_TV_weekend_9",
  "Dur_TV_week_morn_9",
  "Dur_TV_weekend_morn_9",
  "Dur_TV_week_aft_9",
  "Dur_TV_weekend_aft_9",
  "Dur_TV_week_eve_9",
  "Dur_TV_weekend_eve_9",
  "Freq_game_week_9",
  "Freq_game_weekend_9",
  "Dur_game_week_morn_9",
  "Dur_game_weekend_morn_9",
  "Dur_game_week_aft_9",
  "Dur_game_weekend_aft_9",
  "Dur_game_week_eve_9",
  "Dur_game_weekend_eve_9",
  "Freq_chat_9",
  "Dur_chat_daily_9",
  "Freq_social_9",
  "Dur_social_daily_9"
)

# Transform categorical vars into factors and mediation vars into numeric
data_int <- data_int %>% 
  mutate(across(all_of(cat_vars_int), as.factor)) %>%
  mutate(across(starts_with("Parmed"), as.numeric))

glimpse(data_int)

# Train-Test split --------------------------------------------------------

set.seed(123)
int_split <- initial_split(data_int, prop = 0.8, strata = strat_IAT_internet) 
int_train <- training(int_split)
int_test  <- testing(int_split)

# Check if stratification worked
int_test %>%
  count(strat_IAT_internet) %>% 
  mutate(prop = n/sum(n))

int_train %>%
  count(strat_IAT_internet) %>% 
  mutate(prop = n/sum(n))


# Create cross-validation folds -----------------------------------------------

set.seed(123)
cv_folds_int <- vfold_cv(
  int_train,
  v = 10,
  repeats = 50, 
  strata = strat_IAT_internet #stratified by the outcome
)

## ---- CHECK STRATIFICATION ----
cv_folds_int %>%
  mutate(
    prop_high = purrr::map_dbl(
      splits,
      ~ mean(rsample::analysis(.x)$strat_IAT_internet==1)
    )
  )

cv_folds_int %>%
  mutate(
    props = purrr::map(
      splits,
      ~ rsample::analysis(.x) %>%
        count(strat_IAT_internet) %>%
        mutate(prop = n / sum(n))
    )
  ) %>%
  tidyr::unnest(props) %>%
  group_by(strat_IAT_internet) %>%
  summarise(
    mean_prop = mean(prop)
  )


# Create recipes ----------------------------------------------------------


## Early Childhood  -------------------------------------------------------

# Create helper functions for recoding

freq_to_days <- function(x) case_when(
  x == 1 ~ 0, x == 2 ~ 1, x == 3 ~ 2,
  x == 4 ~ 3, x == 5 ~ 4, x == 6 ~ 5
)

dur_to_mins <- function(x) case_when(
  x == 1 ~ 0,   x == 2 ~ 15,  x == 3 ~ 45,
  x == 4 ~ 90,  x == 5 ~ 150, x == 6 ~ 210
)

sp_mins_to_num <- function(sport_var, min_var) case_when(
  sport_var == 0 ~ 0,
  min_var == 1 ~ 15, min_var == 2 ~ 45, min_var == 3 ~ 75
)

recipe_i5 <- recipe(Sum_IAT_internet ~ ., data = int_train) %>% 
  update_role(IDC,strat_IAT_internet, new_role = "ID") %>%
  update_role(INCOME9_R:sum_selfesteem, new_role = "late_childhood") %>%
  update_role(Freq_play_weekdays_5:Dur_social_daily_9, new_role = "remove") %>%
  
  # Impute categorical physical and screen predictors with mode
  step_impute_mode(sports1_child_q1.05y:Dur_game_weeknd_eve_5) %>%
  
  step_mutate(
    # Sports days: factor -> numeric
    across(
      c(sp1days_child_q1.05y, sp2days_child_q1.05y, sp3days_child_q1.05y),
      ~ as.numeric(as.character(.x))
    ),
    # Sports duration: categorical -> minutes
    sp1mins_num = sp_mins_to_num(sports1_child_q1.05y, sp1min_child_q1.05y),
    sp2mins_num = sp_mins_to_num(sports2_child_q1.05y, sp2min_child_q1.05y),
    sp3mins_num = sp_mins_to_num(sports3_child_q1.05y, sp3min_child_q1.05y),
    # Outdoor play frequency & duration: categorical -> days/minutes
    across(
      c(Freq_play_weekdays_5, Freq_play_weekend_5),
      ~ freq_to_days(.x), .names = "{.col}_num"
    ),
    across(
      c(Dur_play_weekdays_morn_5, Dur_play_weekdays_aft_5, Dur_play_weekdays_eve_5,
        Dur_play_weekend_morn_5,  Dur_play_weekend_aft_5,  Dur_play_weekend_eve_5),
      ~ dur_to_mins(.x), .names = "{.col}_num"
    ),
    # TV & gaming frequency: categorical -> days
    across(
      c(Freq_TV_weekdays_5, Freq_TV_weekend_5, Freq_game_week_5, Freq_game_weeknd_5),
      ~ freq_to_days(.x), .names = "{.col}_num"
    ),
    # TV & gaming duration: categorical -> minutes
    across(
      c(Dur_TV_week_morn_5,   Dur_TV_week_after_5,  Dur_TV_week_eve_5,
        Dur_TV_weeknd_morn_5,  Dur_TV_weeknd_after_5, Dur_TV_weeknd_eve_5,
        Dur_game_week_morn_5,  Dur_game_week_aft_5,   Dur_game_week_eve_5,
        Dur_game_weeknd_morn_5, Dur_game_weeknd_aft_5, Dur_game_weeknd_eve_5),
      ~ dur_to_mins(.x), .names = "{.col}_num"
    )
  ) %>%
  
  # Calculate sports daily sum (hours/day)
  step_mutate(
    Sports_dailysum_hours_5 = ((sp1days_child_q1.05y * sp1mins_num) +
                                 (sp2days_child_q1.05y * sp2mins_num) +
                                 (sp3days_child_q1.05y * sp3mins_num)) / 7 / 60
  ) %>%
  
  # Calculate sum scores 
  step_mutate(
    # Outdoor play daily sum (hours/day)
    Play_dailysum_hours_5 = ((Freq_play_weekdays_5_num * (Dur_play_weekdays_morn_5_num +
                                                            Dur_play_weekdays_aft_5_num +
                                                            Dur_play_weekdays_eve_5_num) +
                                Freq_play_weekend_5_num * (Dur_play_weekend_morn_5_num +
                                                             Dur_play_weekend_aft_5_num +
                                                             Dur_play_weekend_eve_5_num)) / 7) / 60,
    
    # Calculate TV daily sum (hours/day)
    TV_dailysum_hours_5 = ((Freq_TV_weekdays_5_num * (Dur_TV_week_morn_5_num +
                                                        Dur_TV_week_after_5_num +
                                                        Dur_TV_week_eve_5_num) +
                              Freq_TV_weekend_5_num * (Dur_TV_weeknd_morn_5_num +
                                                         Dur_TV_weeknd_after_5_num +
                                                         Dur_TV_weeknd_eve_5_num)) / 7) / 60,
    
    # Calculate gaming daily sum (hours/day)
    Game_dailysum_hours_5 = ((Freq_game_week_5_num * (Dur_game_week_morn_5_num +
                                                        Dur_game_week_aft_5_num +
                                                        Dur_game_week_eve_5_num) +
                                Freq_game_weeknd_5_num * (Dur_game_weeknd_morn_5_num +
                                                            Dur_game_weeknd_aft_5_num +
                                                            Dur_game_weeknd_eve_5_num)) / 7) / 60
  ) %>%
  
  # Remove physical and screen vars
  step_rm(sports1_child_q1.05y:Dur_social_daily_9) %>%
  step_rm(starts_with("sp1"), starts_with("sp2"), starts_with("sp3"),
          starts_with("Freq"),starts_with("Dur")) %>%
  
  # Winsorise vars > 6 hours
  step_mutate(
    across(
      c(Sports_dailysum_hours_5, Play_dailysum_hours_5, TV_dailysum_hours_5, Game_dailysum_hours_5),
      ~ if_else(.x > 6, 6, .x)
    )
    
  ) %>%
  
  # Impute missing values with KNN
  step_impute_knn(all_predictors(),
                  impute_with = imp_vars(all_predictors(), 
                                         has_role("late_childhood")),
                  neighbors = 5) %>%  
  
  # Remove late childhood predictors
  step_rm(INCOME9_R:sum_selfesteem) %>%
  
  # Calculate PA sumscore and Winsorize > 6 hours
  step_mutate(PA_dailysum_hours_5 = Sports_dailysum_hours_5 + Play_dailysum_hours_5,
              PA_dailysum_hours_5 = if_else(PA_dailysum_hours_5 > 6, 6, PA_dailysum_hours_5)) %>%
  step_rm(c(Sports_dailysum_hours_5,Play_dailysum_hours_5)) %>%
  
  # Dummy encoding for categorical predictors
  step_dummy(all_nominal_predictors()) %>%
  
  # Remove zero-var columns after dummying
  step_zv(all_predictors()) %>%
  
  # Scale numeric predictors
  step_normalize(all_numeric_predictors()) 


### ---- CHECK RECIPE ----
prep_rec <- prep(recipe_i5, training = int_train)
baked_train <- bake(prep_rec, new_data = NULL)
    # check final set of predictors
names(baked_train)




## Late Childhood ----------------------------------------------------------

# Create helper functions
dur_sports_to_hours <- function(x) case_when(
  x == 1 ~ 0.5, x == 2 ~ 1.5, x == 3 ~ 3, x == 4 ~ 4.5
)

freq_play_to_days <- function(x) case_when(
  x == 1 ~ 0, x == 2 ~ 1.5, x == 3 ~ 3.5, x == 4 ~ 5.5
)

dur_play_to_hours <- function(x) case_when(
  x == 1 ~ 15/60, x == 2 ~ 45/60, x == 3 ~ 90/60,
  x == 4 ~ 150/60, x == 5 ~ 210/60, x == 6 ~ 270/60
)

freq_chat_social_to_days <- function(x) case_when(
  x == 1 ~ 0, x == 2 ~ 0.5, x == 3 ~ 2.5, x == 4 ~ 5, x == 5 ~ 7
)

dur_chat_social_to_hours <- function(x) case_when(
  x == 1 ~ 0.25, x == 2 ~ 0.75, x == 3 ~ 1.5, x == 4 ~ 2.5
)

recipe_i9 <- recipe(Sum_IAT_internet ~ ., data = int_train) %>%
  update_role(IDC, strat_IAT_internet, new_role = "ID") %>%
  update_role(INCOME5_R, MAR_DICH5:Temperament_EC, new_role = "early_childhood") %>%
  update_role(Freq_play_weekdays_5:Dur_social_daily_9, new_role = "remove") %>%
  
  step_impute_mode(Dur_sports_weekly_9:Dur_social_daily_9) %>%
  
  step_mutate(
    # Create numerical vars for unique mappings
    Dur_sports_weekly_9_num  = dur_sports_to_hours(Dur_sports_weekly_9),
    Freq_play_9_num          = freq_play_to_days(Freq_play_9),
    Dur_play_daily_hours_9   = dur_play_to_hours(Dur_play_daily_9),
    Freq_chat_9_num          = freq_chat_social_to_days(Freq_chat_9),
    Dur_chat_9_num           = dur_chat_social_to_hours(Dur_chat_daily_9),
    Freq_social_9_num        = freq_chat_social_to_days(Freq_social_9),
    Dur_social_9_num         = dur_chat_social_to_hours(Dur_social_daily_9),
    
    # TV & gaming frequency: categorical -> days
    across(
      c(Freq_TV_week_9, Freq_TV_weekend_9, Freq_game_week_9, Freq_game_weekend_9),
      ~ freq_to_days(.x), .names = "{.col}_num"
    ),
    
    # TV & gaming duration: categorical -> minutes
    across(
      c(Dur_TV_week_morn_9,    Dur_TV_week_aft_9,    Dur_TV_week_eve_9,
        Dur_TV_weekend_morn_9, Dur_TV_weekend_aft_9, Dur_TV_weekend_eve_9,
        Dur_game_week_morn_9,  Dur_game_week_aft_9,  Dur_game_week_eve_9,
        Dur_game_weekend_morn_9, Dur_game_weekend_aft_9, Dur_game_weekend_eve_9),
      ~ dur_to_mins(.x), .names = "{.col}_num"
    )
  ) %>%
  
  # Calculate daily sum scores
  step_mutate(
    Daily_sportsum_hours_9  = Dur_sports_weekly_9_num / 7,
    Daily_playsum_hours_9   = if_else(Freq_play_9_num == 0, 0,
                                      (Freq_play_9_num * Dur_play_daily_hours_9) / 7),
    Daily_TVsum_hours_9     = ((Freq_TV_week_9_num    * (Dur_TV_week_morn_9_num +
                                                           Dur_TV_week_aft_9_num +
                                                           Dur_TV_week_eve_9_num) +
                                  Freq_TV_weekend_9_num  * (Dur_TV_weekend_morn_9_num +
                                                              Dur_TV_weekend_aft_9_num +
                                                              Dur_TV_weekend_eve_9_num)) / 7) / 60,
    Daily_gamesum_hours_9   = ((Freq_game_week_9_num    * (Dur_game_week_morn_9_num +
                                                             Dur_game_week_aft_9_num +
                                                             Dur_game_week_eve_9_num) +
                                  Freq_game_weekend_9_num  * (Dur_game_weekend_morn_9_num +
                                                                Dur_game_weekend_aft_9_num +
                                                                Dur_game_weekend_eve_9_num)) / 7) / 60,
    Daily_chatsum_hours_9   = if_else(Freq_chat_9_num == 0, 0,
                                      (Freq_chat_9_num * Dur_chat_9_num) / 7),
    Daily_socialsum_hours_9 = if_else(Freq_social_9_num == 0, 0,
                                      (Freq_social_9_num * Dur_social_9_num) / 7)
  ) %>%
  
  # Winsorise outliers at 6 hours
  step_mutate(
    across(
      c(Daily_TVsum_hours_9, Daily_gamesum_hours_9, Daily_chatsum_hours_9, 
        Daily_socialsum_hours_9),
      ~ if_else(.x > 6, 6, .x)
    )
  ) %>%
  
  # Remove redundant vars
  step_rm(sports1_child_q1.05y:Dur_social_daily_9) %>%
  step_rm(Dur_sports_weekly_9_num, Freq_play_9_num, Dur_play_daily_hours_9,
          Freq_TV_week_9_num, Freq_TV_weekend_9_num,
          Dur_TV_week_morn_9_num, Dur_TV_week_aft_9_num, Dur_TV_week_eve_9_num,
          Dur_TV_weekend_morn_9_num, Dur_TV_weekend_aft_9_num, Dur_TV_weekend_eve_9_num,
          Freq_game_week_9_num, Freq_game_weekend_9_num,
          Dur_game_week_morn_9_num, Dur_game_week_aft_9_num, Dur_game_week_eve_9_num,
          Dur_game_weekend_morn_9_num, Dur_game_weekend_aft_9_num, Dur_game_weekend_eve_9_num,
          Freq_chat_9_num, Dur_chat_9_num, Freq_social_9_num, Dur_social_9_num) %>%
  
  # KNN imputation (also utilising early childhood as auxiliary vars)
  step_impute_knn(all_predictors(),
                  impute_with = imp_vars(all_predictors(), has_role("early_childhood")),
                  neighbors = 5) %>%
  
  # Calculate physical activity sum score and winsorize > 6 hours
  step_mutate(PA_dailysum_hours_9 = Daily_sportsum_hours_9 + Daily_playsum_hours_9,
              PA_dailysum_hours_9 = if_else(PA_dailysum_hours_9 > 6, 6, PA_dailysum_hours_9)) %>%
  step_rm(Daily_sportsum_hours_9, Daily_playsum_hours_9) %>%
  
  # Remove early childhood vars
  step_rm(INCOME5_R, MAR_DICH5:Temperament_EC) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())


### ---- CHECK RECIPE ----
prep_rec <- prep(recipe_i9, training = int_train)
baked_train <- bake(prep_rec, new_data = NULL)
# check final predictor names
names(baked_train)

# LASSO MODELS -------------------------------------------------------------

# Define model
lasso_spec <-linear_reg(
  penalty = tune(),   # lambda
  mixture = 1         # pure LASSO
) %>%
  set_engine("glmnet")


# Create hyperparameter grid
set.seed(123)
lasso_grid <- grid_regular(
  penalty(range = c(-4,0)),  # 10^-4 to 1
  levels = 30
)


## EARLY CHILDHOOD MODEL ---------------------------------------------------


### Specify workflow --------------------------------------------------------

lasso_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(lasso_spec)



### Tune the model ----------------------------------------------------------

set.seed(123)
lasso_tuned_i5 <- tune_race_anova(
  lasso_wf_i5,
  resamples = cv_folds_int,
  grid = lasso_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse,mae,rsq)
)

# Display metrics across penalty values
plot_race(lasso_tuned_i5) + 
  labs(title = "LASSO Racing Results - Early Childhood Internet model")


### Assess performance in training set --------------------------------------

collect_metrics(lasso_tuned_i5) %>%
  filter(penalty == select_best(lasso_tuned_i5, metric = "rmse")$penalty) 


### Evaluate results --------------------------------------------------------

lasso_lastfit_i5 <-
  lasso_wf_i5 %>%
  finalize_workflow(select_best(lasso_tuned_i5, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(lasso_lastfit_i5)

lasso_coefficients_i5 <- 
  lasso_lastfit_i5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

lasso_coefficients_i5 %>%
  print(n=Inf)

# Plot observations and predictions
lasso_lastfit_i5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")


# LATE CHILDHOOD MODEL ----------------------------------------------------

### Specify workflow --------------------------------------------------------

lasso_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(lasso_spec) 


### Tune the model ----------------------------------------------------------

set.seed(123)
lasso_tuned_i9 <- tune_race_anova(
  lasso_wf_i9,
  resamples = cv_folds_int,
  grid = lasso_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse,mae,rsq)
)

plot_race(lasso_tuned_i9) +
  labs(title = "LASSO Racing Results - Late Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(lasso_tuned_i9) %>%
  filter(penalty == select_best(lasso_tuned_i9, metric = "rmse")$penalty)

## Evaluate results --------------------------------------------------------

## Final fit and assess performance in test set
lasso_lastfit_i9 <-
  lasso_wf_i9 %>%
  finalize_workflow(select_best(lasso_tuned_i9, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(lasso_lastfit_i9)

lasso_coefficients_i9 <- 
  lasso_lastfit_i9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

lasso_coefficients_i9 %>%
  print(n=Inf)

# Plot observations and predictions
lasso_lastfit_i9 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")

# LINEAR REGRESSION MODELS -------------------------------------------------

# Run linear regression models to compare ML models with baseline

lm_spec <- linear_reg() %>%
  set_engine("lm") %>%
  set_mode("regression")


## Early Childhood ---------------------------------------------------------

### Specify workflow --------------------------------------------------------

lm_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(lm_spec)


### Fit on train set (separately across) CV folds ----------------------------

lm_fit_i5 <- fit_resamples(
  lm_wf_i5,
  resamples = cv_folds_int,
  metrics = metric_set(rmse,rsq)
)

options(pillar.sigfig = 5)
collect_metrics(lm_fit_i5)

### Evaluate results --------------------------------------------------------

lm_lastfit_i5 <- lm_wf_i5 %>%
  last_fit(int_split)

options(pillar.sigfig = 5)
collect_metrics(lm_lastfit_i5)


## Late Childhood ----------------------------------------------------------


### Specify workflow --------------------------------------------------------

lm_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(lm_spec)

### Fit on train set (separately across) CV folds ----------------------------

set.seed(123)
lm_fit_i9 <- fit_resamples(
  lm_wf_i9,
  resamples = cv_folds_int,
  metrics = metric_set(rmse,rsq)
)

options(pillar.sigfig = 5)
collect_metrics(lm_fit_i9)


### Evaluate results -----------------------------------------------------

lm_lastfit_i9 <- lm_wf_i9 %>%
  last_fit(int_split)

options(pillar.sigfig = 5)
collect_metrics(lm_lastfit_i9) 

# Evaluate performance in training set
train_lm_i9 <- predict(lm_fit_i9, int_train) %>%
  bind_cols(int_train)

metrics(train_lm_i9, truth = Sum_IAT_internet, estimate = .pred)



# RIDGE MODEL -------------------------------------------------------------

# Define Ridge model

ridge_spec <-linear_reg(
  penalty = tune(),   # lambda
  mixture = 0         # pure Ridge
) %>%
  set_engine("glmnet")

# Create hyperparameter grid
ridge_grid <- grid_regular(
  penalty(range = c(-4,1)),  # 10^-4 to 10
  levels = 30
)


## EARLY CHILDHOOD RIDGE MODEL ---------------------------------------------------

### Specify workflow --------------------------------------------------------

ridge_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(ridge_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
ridge_tuned_i5 <- tune_race_anova(
  ridge_wf_i5,
  resamples = cv_folds_int,
  grid = ridge_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(ridge_tuned_i5) +
  labs(title = "Ridge Racing Results - Early Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(ridge_tuned_i5) %>%
  filter(penalty == select_best(ridge_tuned_i5, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

ridge_fit_i5 <-
  ridge_wf_i5 %>%
  finalize_workflow(select_best(ridge_tuned_i5, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(ridge_fit_i5)

ridge_coefficients_i5 <- 
  ridge_fit_i5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

ridge_coefficients_i5 %>%
  print(n=Inf)


## LATE CHILDHOOD RIDGE MODEL ----------------------------------------------

### Specify workflow --------------------------------------------------------

ridge_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(ridge_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
ridge_tuned_i9 <- tune_race_anova(
  ridge_wf_i9,
  resamples = cv_folds_int,
  grid = ridge_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(ridge_tuned_i9) +
  labs(title = "Ridge Racing Results - Late Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(ridge_tuned_i9) %>%
  filter(penalty == select_best(ridge_tuned_i9, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

ridge_fit_i9 <-
  ridge_wf_i9 %>%
  finalize_workflow(select_best(ridge_tuned_i9, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(ridge_fit_i9)

ridge_coefficients_i9 <- 
  ridge_fit_i9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

ridge_coefficients_i9 %>%
  print(n=Inf)



# ELASTIC NET MODELS -------------------------------------------------------

# Define Elastic Net model

elastic_spec <-linear_reg(
  penalty = tune(),   # lambda
  mixture = tune(),   # alpha (0 = Ridge, 1 = LASSO)
) %>%
  set_engine("glmnet")

# Create hyperparameter grid

set.seed(123)
elastic_grid <- grid_space_filling(
  penalty(range = c(-4,0)),  # lambda
  mixture(), # alpha: 0 (LASSO) to 1 (Ridge)
  type = 'latin_hypercube',
  size = 50 
)


## EARLY CHILDHOOD ELASTIC NET MODEL ---------------------------------------


### Specify workflow --------------------------------------------------------

elastic_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(elastic_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
elastic_tuned_i5 <- tune_race_anova(
  elastic_wf_i5,
  resamples = cv_folds_int,
  grid = elastic_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(elastic_tuned_i5) +
  labs(title = "ENet Racing Results - Early Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(elastic_tuned_i5) %>%
  filter(mixture == select_best(elastic_tuned_i5, metric = "rmse")$mixture,
         penalty == select_best(elastic_tuned_i5, metric = "rmse")$penalty)

### Evaluate results --------------------------------------------------------

elastic_fit_i5 <-
  elastic_wf_i5 %>%
  finalize_workflow(select_best(elastic_tuned_i5, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(elastic_fit_i5)

elastic_coefficients_i5 <- 
  elastic_fit_i5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

elastic_coefficients_i5 %>%
  print(n=Inf)

# Plot observations and predictions
elastic_fit_i5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")


## LATE CHILDHOOD ELASTIC NET MODEL ----------------------------------------

### Specify workflow --------------------------------------------------------

elastic_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(elastic_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
elastic_tuned_i9 <- tune_race_anova(
  elastic_wf_i9,
  resamples = cv_folds_int,
  grid = elastic_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(elastic_tuned_i9) +
  labs(title = "ENet Racing Results - Late Childhood Internet Model")

### Assess performance in training set --------------------------------------

collect_metrics(elastic_tuned_i9) %>%
  filter(mixture == select_best(elastic_tuned_i9, metric = "rmse")$mixture,
         penalty == select_best(elastic_tuned_i9, metric = "rmse")$penalty)

### Evaluate results --------------------------------------------------------

elastic_fit_i9 <-
  elastic_wf_i9 %>%
  finalize_workflow(select_best(elastic_tuned_i9, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(elastic_fit_i9)

elastic_coefficients_i9 <- 
  elastic_fit_i9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

elastic_coefficients_i9 %>%
  print(n=Inf)

# Plot observations and predictions
elastic_fit_i9 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")




# INTERACTIONS IN LINEAR MODELS -------------------------------------------

## Define recipes ----------------------------------------------------------

### Early Childhood ---------------------------------------------------------

# Get predictor names after dummying (from a prepped recipe)
prepped_i5 <- prep(recipe_i5)
pred_names_i5 <- names(bake(prepped_i5, new_data = NULL, all_predictors()))

# Extract original variable stem (before "_X" suffix)
get_stem <- function(x) sub("_X\\d+$", "", x)

# Keep only pairs from DIFFERENT original variables
valid_pairs_i5 <- combn(pred_names_i5, 2, simplify = FALSE) %>%
  keep(~ get_stem(.x[1]) != get_stem(.x[2]))

interaction_terms_ec <- map(valid_pairs_i5, ~ as.formula(paste("~", .x[1], ":", .x[2])))

recipe_i5_int <- recipe_i5 %>% 
  reduce(interaction_terms_ec, ~ step_interact(.x, terms = .y), .init = .)

prepped_i5_int <- prep(recipe_i5_int)
baked_i5_int <- bake(prepped_i5_int, new_data = NULL)
names(baked_i5_int)

### Late Childhood ----------------------------------------------------------

prepped_i9 <- prep(recipe_i9)
pred_names_i9 <- names(bake(prepped_i9, new_data = NULL, all_predictors()))


# Keep only pairs from DIFFERENT original variables
valid_pairs_i9 <- combn(pred_names_i9, 2, simplify = FALSE) %>%
  keep(~ get_stem(.x[1]) != get_stem(.x[2]))

interaction_terms_lc <- map(valid_pairs_i9, ~ as.formula(paste("~", .x[1], ":", .x[2])))

recipe_i9_int <- recipe_i9 %>% 
  reduce(interaction_terms_lc, ~ step_interact(.x, terms = .y), .init = .)

prepped_i9_int <- prep(recipe_i9_int)
baked_i9_int <- bake(prepped_i9_int, new_data = NULL)
names(baked_i9_int) 


## Specify workflows -------------------------------------------------------

lasso_wf_i5_int <- workflow() %>%
  add_recipe(recipe_i5_int) %>%
  add_model(lasso_spec)

lasso_wf_i9_int <- workflow() %>%
  add_recipe(recipe_i9_int) %>%
  add_model(lasso_spec)

ridge_wf_i5_int <- workflow() %>%
  add_recipe(recipe_i5_int) %>%
  add_model(ridge_spec)

ridge_wf_i9_int <- workflow() %>%
  add_recipe(recipe_i9_int) %>%
  add_model(ridge_spec)

elastic_wf_i5_int <- workflow() %>%
  add_recipe(recipe_i5_int) %>%
  add_model(elastic_spec)

elastic_wf_i9_int <- workflow() %>%
  add_recipe(recipe_i9_int) %>%
  add_model(elastic_spec)


## Evaluate results --------------------------------------------------------

### Early Childhood ---------------------------------------------------------

## Assess performance in training set 
collect_metrics(lasso_tuned_i5_int) %>%
  filter(penalty == select_best(lasso_tuned_i5_int, metric = "rmse")$penalty)

## Final fit and assess performance in test set
lasso_fit_i5_int <-
  lasso_wf_i5_int %>%
  finalize_workflow(select_best(lasso_tuned_i5_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(lasso_fit_i5_int)

lasso_coefficients_i5_int <- 
  lasso_fit_i5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

lasso_coefficients_i5_int %>%
  print(n=Inf)


### Late Childhood ----------------------------------------------------------


## Assess performance in training set 
collect_metrics(lasso_tuned_i9_int) %>%
  filter(penalty == select_best(lasso_tuned_i9_int, metric = "rmse")$penalty)

## Final fit and assess performance in test set
lasso_fit_i9_int <-
  lasso_wf_i9_int %>%
  finalize_workflow(select_best(lasso_tuned_i9_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(lasso_fit_i9_int)

lasso_coefficients_i9_int <- 
  lasso_fit_i9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

lasso_coefficients_i9_int %>%
  print(n=Inf)


# Early Childhood Ridge

ridge_fit_i5_int <-
  ridge_wf_i5_int %>%
  finalize_workflow(select_best(ridge_tuned_i5_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(ridge_fit_i5_int)

ridge_coefficients_i5_int <- 
  ridge_fit_i5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

ridge_coefficients_i5_int %>%
  print(n=Inf)

# Late Childhood Ridge

ridge_fit_i9_int <-
  ridge_wf_i9_int %>%
  finalize_workflow(select_best(ridge_tuned_i9_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(ridge_fit_i9_int)

ridge_coefficients_i9_int <- 
  ridge_fit_i9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

ridge_coefficients_i9_int %>%
  print(n=Inf)

# Early Childhood Elastic Net

elastic_fit_i5_int <-
  elastic_wf_i5_int %>%
  finalize_workflow(select_best(elastic_tuned_i5_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(elastic_fit_i5_int)

elastic_coefficients_i5_int <- 
  elastic_fit_i5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

elastic_coefficients_i5_int %>%
  print(n=Inf)

# Late Childhood Elastic Net

elastic_fit_i9_int <-
  elastic_wf_i9_int %>%
  finalize_workflow(select_best(elastic_tuned_i9_int, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(elastic_fit_i9_int)

elastic_coefficients_i9_int <- 
  elastic_fit_i9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

elastic_coefficients_i9_int %>%
  print(n=Inf)

# RANDOM FOREST MODELS ----------------------------------------------------

# Define model

rf_spec <- rand_forest(
  trees = 1000,
  mtry = tune(),
  min_n = tune()
) %>%
  set_mode("regression") %>%
  set_engine("ranger", importance = "permutation")

# Create hyperparameter grid

set.seed(123)
rf_grid <- grid_space_filling(   
  mtry = mtry_prop(),   
  min_n(),
  type = 'latin_hypercube',
  size = 50
)


# Tune the model ----------------------------------------------------------


## EARLY CHILDHOOD FOREST MODEL ------------------------------------------

### Specify workflow --------------------------------------------------------

rf_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(rf_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
rf_tuned_i5 <- tune_race_anova(
  rf_wf_i5,
  resamples = cv_folds_int,
  grid = rf_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(rf_tuned_i5) +
  labs(title = "Random Forest Racing Results - Early Childhood Internet Model")

### Assess performance in training set --------------------------------------

collect_metrics(rf_tuned_i5) %>%
  filter(.config == select_best(rf_tuned_i5, metric = "rmse")$.config)

### Evaluate results --------------------------------------------------------

rf_fit_i5 <-
  rf_wf_i5 %>%
  finalize_workflow(select_best(rf_tuned_i5, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(rf_fit_i5)

rf_fit_i5 %>% 
  extract_fit_parsnip() %>%  # extracts the fitted parsnip model
  vip(num_features = 20, geom = "col")  

# Plot observations and predictions
rf_fit_i5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")



## LATE CHILDHOOD FOREST MODEL ------------------------------------------

### Specify workflow --------------------------------------------------------

rf_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(rf_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
rf_tuned_i9 <- tune_race_anova(
  rf_wf_i9,
  resamples = cv_folds_int,
  grid = rf_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)


### Assess performance in training set --------------------------------------

collect_metrics(rf_tuned_i9) %>%
  filter(mtry == select_best(rf_tuned_i9, metric = "rmse")$mtry,
         min_n == select_best(rf_tuned_i9, metric = "rmse")$min_n)

### Evaluate results --------------------------------------------------------

rf_fit_i9 <-
  rf_wf_i9 %>%
  finalize_workflow(select_best(rf_tuned_i9, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(rf_fit_i9)

rf_fit_i9 %>% 
  extract_fit_parsnip() %>%  # extracts the fitted parsnip model
  vip(num_features = 20, geom = "col") 

# Plot observations and predictions
rf_fit_i9 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")


# GRADIENT BOOSTING MODELS -------------------------------------------------


# Define model 

xgb_spec <- boost_tree(
  trees = 1000,         # number of trees
  tree_depth = tune(),    # max depth
  min_n = tune(),
  loss_reduction = tune(), # gamma
  sample_size = tune(),
  mtry = tune(),
  learn_rate = tune(),   # shrinkage
  stop_iter = 20,
) %>%
  set_engine("xgboost", validation = 0.2, counts = FALSE) %>%
  set_mode("regression")

# Create hyperparameter grid

set.seed(123)
xgb_grid <- grid_space_filling(   
  tree_depth(),    # max depth (range = c(1L,6L))
  min_n(),
  loss_reduction(), # gamma
  sample_size = sample_prop(),
  mtry = mtry_prop(),
  learn_rate(range = c(-3,-1)), # learning rate: recommended range 0.001 - 0.1 (range = c(-3,-1))
  type = 'latin_hypercube',
  size = 50
)


## EARLY CHILDHOOD BOOSTING MODEL ------------------------------------------

### Specify workflow --------------------------------------------------------

xgb_wf_i5 <- workflow() %>%
  add_recipe(recipe_i5) %>%
  add_model(xgb_spec)


### Tune the model ----------------------------------------------------------

#Parallel processing
#doParallel::registerDoParallel()

set.seed(123)
xgb_tuned_i5 <- tune_race_anova(
  xgb_wf_i5,
  resamples = cv_folds_int,
  grid = xgb_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, mae)
)

plot_race(xgb_tuned_i5) +
  labs(title = "XGBoost Racing Results - Early Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(xgb_tuned_i5) %>%
  filter(.config == select_best(xgb_tuned_i5, metric = "rmse")$.config)

### Evaluate results --------------------------------------------------------

xgb_fit_i5 <-
  xgb_wf_i5 %>%
  finalize_workflow(select_best(xgb_tuned_i5, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(xgb_fit_i5)

xgb_fit_i5 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") + 
  labs(title = "XGBoost Predictor Importance - Early Childhood Internet Model")

# Plot observations and predictions
xgb_fit_i5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")

# LATE CHILDHOOD BOOSTING MODEL -------------------------------------------


### Specify workflow --------------------------------------------------------

xgb_wf_i9 <- workflow() %>%
  add_recipe(recipe_i9) %>%
  add_model(xgb_spec)


### Tune the model ----------------------------------------------------------

#Parallel processing
#doParallel::registerDoParallel()

set.seed(123)
xgb_tuned_i9 <- tune_race_anova(
  xgb_wf_i9,
  resamples = cv_folds_int,
  grid = xgb_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq, mae)
)

plot_race(xgb_tuned_i9) +
  labs(title = "XGBoost Racing Results - Late Childhood Internet Model")


### Assess performance in training set --------------------------------------

collect_metrics(xgb_tuned_i9) %>%
  filter(.config == select_best(xgb_tuned_i9, metric = "rmse")$.config)

## Evaluate results in test set --------------------------------------------------------

xgb_fit_i9 <-
  xgb_wf_i9 %>%
  finalize_workflow(select_best(xgb_tuned_i9, metric = "rmse")) %>%
  last_fit(int_split)

collect_metrics(xgb_fit_i9)

xgb_fit_i9 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") + 
  labs(title = "XGBoost Predictor Importance - Late Childhood Internet Model")

# Plot observations and predictions
xgb_fit_i9 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_internet, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")
