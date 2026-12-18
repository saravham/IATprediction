################################################################################
#            LASSO, Ridge, Elastic Net and Gradient Boosting models            #
#                                                                              #
#                               IAT GAMING                                     #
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

# Load and prep gaming data
## Create categorical var for stratification
## Filter non-missing IAT gaming
## Remove internet vars
data_game <- read_sav("./Final_Data_AllPredictors_NoImp2.sav")

data_game <- data_game %>%
  filter(GR1203 == 1) %>%
  filter(!is.na(Sum_IAT_gaming)) %>% 
  filter(gamer == 1) %>%
  mutate(pct_miss_EC = rowMeans(is.na(across(GENDER:Temperament_EC))),
         pct_miss_LC = rowMeans(is.na(across(c(GENDER,ETHNC_MIG,EDUCM_R,EDUCP_R,INCOME9_R:sum_selfesteem))))) %>%
  filter(pct_miss_EC <= 0.50 & pct_miss_LC <= 0.50) %>%
  mutate(strat_IAT_gaming = factor(ntile(Sum_IAT_gaming,3))) %>% # or stratify by people outcome > 20: if_else(Sum_IAT_gaming > 20, 1, 0)
  select(-Sum_IAT_internet,-gamer, -GR1203, -pct_miss_EC, -pct_miss_LC) 

# Identify categorical variables and change to factors
cat_vars_game <- c(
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
  "strat_IAT_gaming",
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
data_game <- data_game %>% 
  mutate(across(all_of(cat_vars_game), as.factor)) %>%
  mutate(across(starts_with("Parmed"), as.numeric))

glimpse(data_game)

# Train-Test split --------------------------------------------------------

set.seed(123)
game_split <- initial_split(data_game, prop = 0.8, strata = strat_IAT_gaming) 
game_train <- training(game_split)
game_test  <- testing(game_split)

# Check if stratification worked
game_test %>%
  count(strat_IAT_gaming) %>% 
  mutate(prop = n/sum(n))

game_train %>%
  count(strat_IAT_gaming) %>% 
  mutate(prop = n/sum(n))

# Create cross-validation folds -----------------------------------------------

set.seed(123)
cv_folds_game <- vfold_cv(
  game_train,
  v = 10,
  repeats = 50, 
  strata = strat_IAT_gaming #stratified by the outcome
)

## ---- CHECK STRATIFICATION ----
cv_folds_game %>%
  mutate(
    prop_high = purrr::map_dbl(
      splits,
      ~ mean(rsample::analysis(.x)$strat_IAT_gaming==1)
    )
  )



# Create recipes ----------------------------------------------------------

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


## Early Childhood ----------------------------------------------------

recipe_g5 <- recipe(Sum_IAT_gaming ~ ., data = game_train) %>% 
  update_role(IDC,strat_IAT_gaming, new_role = "ID") %>%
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
prep_rec <- prep(recipe_g5, training = game_train)
baked_train <- bake(prep_rec, new_data = NULL)
   # check final set of predictors
names(baked_train)

# 1) No missing values after imputation
stopifnot(!anyNA(baked_train))

# 2) Check scaling (means ≈ 0, SDs ≈ 1)
baked_train %>%
  select(where(is.numeric), -c(IDC,Sum_IAT_gaming)) %>%
  summarise(across(everything(),
                   list(mean = mean, sd = sd)))


## Late Childhood ------------------------------------------------------------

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

recipe_g9 <- recipe(Sum_IAT_gaming ~ ., data = game_train) %>%
  update_role(IDC, strat_IAT_gaming, new_role = "ID") %>%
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
prep_rec <- prep(recipe_g9, training = game_train)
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
lasso_grid <- grid_regular(
  penalty(range = c(-4,0)),  
  levels = 30
)



## EARLY CHILDHOOD MODEL ---------------------------------------------------


### Specify workflow --------------------------------------------------------

lasso_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(lasso_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
lasso_tuned_g5 <- tune_race_anova(
  lasso_wf_g5,
  resamples = cv_folds_game,
  grid = lasso_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse,mae,rsq)
)

plot_race(lasso_tuned_g5) +
  labs(title = "LASSO Racing Results - Early Childhood Gaming Model")


### Evaluate results --------------------------------------------------------

lasso_lastfit_g5 <-
  lasso_wf_g5 %>%
  finalize_workflow(select_best(lasso_tuned_g5, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(lasso_lastfit_g5)

lasso_coefficients_g5 <- 
  lasso_lastfit_g5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

lasso_coefficients_g5 %>%
  print(n=Inf)


# Plot observations and predictions
lasso_lastfit_g5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_gaming, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")

# Get bootstrapped confidence intervals
set.seed(123)
lasso_g5_boot <- int_pctl(lasso_tuned_g5,
                          parameters = select_best(lasso_tuned_g5, metric = "rmse"),
                          times = 2000,
                          alpha = 0.05)

# LATE CHILDHOOD MODEL ----------------------------------------------------


### Specify workflow --------------------------------------------------------

lasso_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(lasso_spec)  


### Tune the model ----------------------------------------------------------

set.seed(123)
lasso_tuned_g9 <- tune_race_anova(
  lasso_wf_g9,
  resamples = cv_folds_game,
  grid = lasso_grid,
  control = control_race(save_pred = TRUE,
                         burn_in = 20),
  metrics = metric_set(rmse,mae,rsq)
)

plot_race(lasso_tuned_g9) +
  labs(title = "LASSO Racing Results - Late Childhood Gaming Model")


### Evaluate results --------------------------------------------------------

lasso_lastfit_g9 <-
  lasso_wf_g9 %>%
  finalize_workflow(select_best(lasso_tuned_g9, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(lasso_fit_g9)

lasso_coefficients_g9 <- 
  lasso_lastfit_g9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

lasso_coefficients_g9 %>%
  print(n=Inf)

# LINEAR REGRESSION MODELS -------------------------------------------------

# Run linear regression models to compare ML models with baseline

lm_spec <- linear_reg() %>%
  set_engine("lm") %>%
  set_mode("regression")


## Early Childhood ---------------------------------------------------------

### Specify workflow --------------------------------------------------------

lm_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(lm_spec)


### Fit on train set (separately across) CV folds ----------------------------

set.seed(123)
lm_fit_g5 <- fit_resamples(
  lm_wf_g5,
  resamples = cv_folds_game,
  metrics = metric_set(rmse,rsq)
)

options(pillar.sigfig = 5)
collect_metrics(lm_fit_g5)


### Evaluate results -----------------------------------------------------


lm_lastfit_g5 <- lm_wf_g5 %>%
  last_fit(game_split)

options(pillar.sigfig = 5)
collect_metrics(lm_lastfit_g5)


## Late Childhood ----------------------------------------------------------


### Specify workflow --------------------------------------------------------

lm_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(lm_spec)

### Fit on train set (separately across) CV folds ----------------------------

set.seed(123)
lm_fit_g9 <- fit_resamples(
  lm_wf_g9,
  resamples = cv_folds_game,
  metrics = metric_set(rmse,rsq)
)

options(pillar.sigfig = 5)
collect_metrics(lm_fit_g9)


### Evaluate results -----------------------------------------------------

lm_lastfit_g9 <- lm_wf_g9 %>%
  last_fit(game_split)

options(pillar.sigfig = 5)
collect_metrics(lm_lastfit_g9)


# RIDGE MODELS -------------------------------------------------------------

# Define Ridge model

ridge_spec <-linear_reg(
  penalty = tune(),   # lambda
  mixture = 0         # pure Ridge
) %>%
  set_engine("glmnet")

# Create hyperparameter grid
ridge_grid <- grid_regular(
  penalty(range = c(-4, 1)),  # 10^-4 to 1
  levels = 30
)


## EARLY CHILDHOOD RIDGE MODEL ---------------------------------------------------

### Specify workflow --------------------------------------------------------

ridge_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(ridge_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
ridge_tuned_g5 <- tune_race_anova(
  ridge_wf_g5,
  resamples = cv_folds_game,
  grid = ridge_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(ridge_tuned_g5) +
  labs(title = "Ridge Racing Results - Early Childhood Gaming Model")

### Assess performance in training set --------------------------------------

collect_metrics(ridge_tuned_g5) %>%
  filter(penalty == select_best(lasso_tuned_g5, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

ridge_lastfit_g5 <-
  ridge_wf_g5 %>%
  finalize_workflow(select_best(ridge_tuned_g5, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(ridge_lastfit_g5)

ridge_coefficients_g5 <- 
  ridge_lastfit_g5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

ridge_coefficients_g5 %>%
  print(n=Inf)

# Plot observations and predictions
ridge_lastfit_g5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_gaming, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")


## LATE CHILDHOOD RIDGE MODEL ----------------------------------------------

### Specify workflow --------------------------------------------------------

ridge_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(ridge_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
ridge_tuned_g9 <- tune_race_anova(
  ridge_wf_g9,
  resamples = cv_folds_game,
  grid = ridge_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(ridge_tuned_g9) +
  labs(title = "Ridge Racing Results - Late Childhood Gaming Model")

### Assess performance in training set --------------------------------------

collect_metrics(ridge_tuned_g9) %>%
  filter(penalty == select_best(lasso_tuned_g9, metric = "rmse")$penalty)

### Evaluate results --------------------------------------------------------

ridge_fit_g9 <-
  ridge_wf_g9 %>%
  finalize_workflow(select_best(ridge_tuned_g9, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(ridge_fit_g9)

ridge_coefficients_g9 <- 
  ridge_fit_g9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

ridge_coefficients_g9 %>%
  print(n=Inf)

# ELASTIC NET MODELS -------------------------------------------------------

# Define Elastic Net model

elastic_spec <-linear_reg(
  penalty = tune(),   # lambda
  mixture = tune(),   # alpha (also tuned for Elastic Net)
) %>%
  set_engine("glmnet")

# Create hyperparameter grid

set.seed(123)
elastic_grid <- grid_space_filling(
  penalty(range = c(-4,0)),  # lambda
  mixture(), # alpha: 0 (LASSO) to 1 (Ridge)
  type = 'latin_hypercube',
  size = 30 
)



## EARLY CHILDHOOD ELASTIC NET MODEL ---------------------------------------


### Specify workflow --------------------------------------------------------

elastic_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(elastic_spec)

### Tune the model ----------------------------------------------------------

set.seed(123)
elastic_tuned_g5 <- tune_race_anova( # Use racing here
  elastic_wf_g5,
  resamples = cv_folds_game,
  grid = elastic_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(elastic_tuned_g5) +
  labs(title = "ENet Racing Results - Early Childhood Gaming Model")

### Assess performance in training set --------------------------------------

collect_metrics(elastic_tuned_g5) %>%
  filter(penalty == select_best(elastic_tuned_g5, metric = "rmse")$penalty)

### Evaluate results --------------------------------------------------------

elastic_fit_g5 <-
  elastic_wf_g5 %>%
  finalize_workflow(select_best(elastic_tuned_g5, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(elastic_fit_g5)

elastic_coefficients_g5 <- 
  elastic_fit_g5 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

elastic_coefficients_g5 %>%
  print(n=Inf)


## LATE CHILDHOOD ELASTIC NET MODEL ----------------------------------------

### Specify workflow --------------------------------------------------------

elastic_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(elastic_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
elastic_tuned_g9 <- tune_race_anova(
  elastic_wf_g9,
  resamples = cv_folds_game,
  grid = elastic_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq)
)

plot_race(elastic_tuned_g9) +
  labs(title = "ENet Racing Results - Late Childhood Gaming Model")


### Assess performance in training set --------------------------------------

collect_metrics(elastic_tuned_g9) %>%
  filter(penalty == select_best(elastic_tuned_g9, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

elastic_fit_g9 <-
  elastic_wf_g9 %>%
  finalize_workflow(select_best(elastic_tuned_g9, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(elastic_fit_g9)

elastic_coefficients_g9 <- 
  elastic_fit_g9 %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)    

elastic_coefficients_g9 %>%
  print(n=Inf)


# INTERACTION EFFECTS IN LINEAR MODELS ------------------------------------


## Define recipes ----------------------------------------------------------


### Early Childhood ---------------------------------------------------------

# Get predictor names after dummying (from a prepped recipe)
prepped_g5 <- prep(recipe_g5)
pred_names_g5 <- names(bake(prepped_g5, new_data = NULL, all_predictors()))

# Extract original variable stem (before "_X" suffix)
get_stem <- function(x) sub("_X\\d+$", "", x)

# Keep only pairs from DIFFERENT original variables
valid_pairs_g5 <- combn(pred_names_g5, 2, simplify = FALSE) %>%
  keep(~ get_stem(.x[1]) != get_stem(.x[2]))

interaction_terms_ec <- map(valid_pairs_g5, ~ as.formula(paste("~", .x[1], ":", .x[2])))

recipe_g5_int <- recipe_g5 %>% 
  reduce(interaction_terms_ec, ~ step_interact(.x, terms = .y), .init = .)

prepped_rec <- prep(recipe_g5_int)
baked_rec <- bake(prepped_rec, new_data = NULL)
names(baked_rec)

### Late Childhood ----------------------------------------------------------

prepped_g9 <- prep(recipe_g9)
pred_names_g9 <- names(bake(prepped_g9, new_data = NULL, all_predictors()))


# Keep only pairs from DIFFERENT original variables
valid_pairs_g9 <- combn(pred_names_g9, 2, simplify = FALSE) %>%
  keep(~ get_stem(.x[1]) != get_stem(.x[2]))

interaction_terms_lc <- map(valid_pairs_g9, ~ as.formula(paste("~", .x[1], ":", .x[2])))

recipe_g9_int <- recipe_g9 %>% 
  reduce(interaction_terms_lc, ~ step_interact(.x, terms = .y), .init = .)

prepped_rec <- prep(recipe_g9_int)
baked_rec <- bake(prepped_rec, new_data = NULL)
names(baked_rec)


### Specify workflows -------------------------------------------------------

lasso_wf_g5_int <- workflow() %>%
  add_recipe(recipe_g5_int) %>%
  add_model(lasso_spec)

lasso_wf_g9_int <- workflow() %>%
  add_recipe(recipe_g9_int) %>%
  add_model(lasso_spec)

ridge_wf_g5_int <- workflow() %>%
  add_recipe(recipe_g5_int) %>%
  add_model(ridge_spec)

ridge_wf_g9_int <- workflow() %>%
  add_recipe(recipe_g9_int) %>%
  add_model(ridge_spec)

elastic_wf_g5_int <- workflow() %>%
  add_recipe(recipe_g5_int) %>%
  add_model(elastic_spec)

elastic_wf_g9_int <- workflow() %>%
  add_recipe(recipe_g9_int) %>%
  add_model(elastic_spec)


### Evaluate results --------------------------------------------------------

# Early Childhood LASSO

lasso_fit_g5_int <-
  lasso_wf_g5_int %>%
  finalize_workflow(select_best(lasso_tuned_g5_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(lasso_fit_g5_int)

lasso_coefficients_g5_int <- 
  lasso_fit_g5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

lasso_coefficients_g5_int %>%
  print(n=Inf)

# Late Childhood LASSO

lasso_fit_g9_int <-
  lasso_wf_g9_int %>%
  finalize_workflow(select_best(lasso_tuned_g9_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(lasso_fit_g9_int)

lasso_coefficients_g9_int <- 
  lasso_fit_g9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

lasso_coefficients_g9_int %>%
  print(n=Inf)


# Early Childhood Ridge

ridge_fit_g5_int <-
  ridge_wf_g5_int %>%
  finalize_workflow(select_best(ridge_tuned_g5_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(ridge_fit_g5_int)

ridge_coefficients_g5_int <- 
  ridge_fit_g5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

ridge_coefficients_g5_int %>%
  print(n=Inf)

# Late Childhood Ridge

ridge_fit_g9_int <-
  ridge_wf_g9_int %>%
  finalize_workflow(select_best(ridge_tuned_g9_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(ridge_fit_g9_int)

ridge_coefficients_g9_int <- 
  ridge_fit_g9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

ridge_coefficients_g9_int %>%
  print(n=Inf)

# Early Childhood Elastic Net

elastic_fit_g5_int <-
  elastic_wf_g5_int %>%
  finalize_workflow(select_best(elastic_tuned_g5_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(elastic_fit_g5_int)

elastic_coefficients_g5_int <- 
  elastic_fit_g5_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

elastic_coefficients_g5_int %>%
  print(n=Inf)

# Late Childhood Elastic Net

elastic_fit_g9_int <-
  elastic_wf_g9_int %>%
  finalize_workflow(select_best(elastic_tuned_g9_int, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(elastic_fit_g9_int)

elastic_coefficients_g9_int <- 
  elastic_fit_g9_int %>%
  extract_fit_parsnip() %>%        # pulls the parsnip model object
  tidy() %>%                        # converts to tidy tibble
  filter(term != "(Intercept)") %>% # remove intercept
  arrange(desc(abs(estimate))) %>%
  filter(estimate != 0)  

elastic_coefficients_g9_int %>%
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
  size = 30
)


# Tune the model ----------------------------------------------------------


## EARLY CHILDHOOD FOREST MODEL ------------------------------------------

### Specify workflow --------------------------------------------------------

rf_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(rf_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
rf_tuned_g5 <- tune_race_anova(
  rf_wf_g5,
  resamples = cv_folds_game,
  grid = rf_grid,
  control = control_race(save_pred = TRUE,
                         burn_in = 10),
  metrics = metric_set(rmse, rsq)
)

### Assess performance in training set --------------------------------------

collect_metrics(rf_tuned_g5) %>%
  filter(penalty == select_best(rf_tuned_g5, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

rf_fit_g5 <-
  rf_wf_g5 %>%
  finalize_workflow(select_best(rf_tuned_g5, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(rf_fit_g5)

rf_fit_g5 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") +
  labs(title = "Random Forest Predictor Importance - Early Childhood Gaming Model")

## LATE CHILDHOOD FOREST MODEL ------------------------------------------

### Specify workflow --------------------------------------------------------

rf_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(rf_spec)


### Tune the model ----------------------------------------------------------

set.seed(123)
rf_tuned_g9 <- tune_race_anova(
  rf_wf_g9,
  resamples = cv_folds_game,
  grid = rf_grid,
  control = control_race(save_pred = TRUE,
                         burn_in = 10),
  metrics = metric_set(rmse, rsq)
)

### Assess performance in training set --------------------------------------

collect_metrics(rf_tuned_g9) %>%
  filter(penalty == select_best(rf_tuned_g9, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

rf_fit_g9 <-
  rf_wf_g9 %>%
  finalize_workflow(select_best(rf_tuned_g9, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(rf_fit_g9)

rf_fit_g9 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") +
  labs(title = "Random Forest Predictor Importance - Late Childhood Gaming Model")


# GRADIENT BOOSTING MODEL -------------------------------------------------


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
  tree_depth(range = c(1L,6L)),    # max depth
  min_n(),
  loss_reduction(), # gamma
  sample_size = sample_prop(),
  mtry = mtry_prop(),
  learn_rate(range = c(-3,-1)), # learning rate: recommended range 0.001 - 0.1
  type = 'latin_hypercube',
  size = 50
)



## EARLY CHILDHOOD BOOSTING MODEL ------------------------------------------


### Specify workflow --------------------------------------------------------

xgb_wf_g5 <- workflow() %>%
  add_recipe(recipe_g5) %>%
  add_model(xgb_spec)


### Tune the model ----------------------------------------------------------

#Parallel processing
#doParallel::registerDoParallel()

set.seed(123)
xgb_tuned_g5 <- tune_race_anova(
  xgb_wf_g5,
  resamples = cv_folds_game,
  grid = xgb_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, mae)
)

plot_race(xgb_tuned_g5) +
  labs(title = "XGBoost Racing Results - Early Childhood Gaming Model")


### Assess performance in training set --------------------------------------

collect_metrics(xgb_tuned_g5) %>%
  filter(penalty == select_best(xgb_tuned_g5, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

xgb_lastfit_g5 <-
  xgb_wf_g5 %>%
  finalize_workflow(select_best(xgb_tuned_g5, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(xgb_lastfit_g5)

xgb_lastfit_g5 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") +
  labs(title = "XGBoost Predictor Importance - Early Childhood Gaming Model")

# Plot predictions vs observations
xgb_lastfit_g5 %>%
  collect_predictions() %>%
  ggplot(aes(x = Sum_IAT_gaming, y = .pred)) +
  geom_abline(lty = 2) +
  geom_point(alpha = 0.5) +
  coord_obs_pred() +
  labs(x = "Observed", y = "Predicted")


# LATE CHILDHOOD BOOSTING MODEL -------------------------------------------


### Specify workflow --------------------------------------------------------

xgb_wf_g9 <- workflow() %>%
  add_recipe(recipe_g9) %>%
  add_model(xgb_spec)


### Tune the model ----------------------------------------------------------

#Parallel processing
#doParallel::registerDoParallel()

set.seed(123)
xgb_tuned_g9 <- tune_race_anova(
  xgb_wf_g9,
  resamples = cv_folds_game,
  grid = xgb_grid,
  control = control_race(save_pred = TRUE),
  metrics = metric_set(rmse, rsq, mae)
)

plot_race(xgb_tuned_g9) +
  labs(title = "XGBoost Racing Results - Late Childhood Gaming Model")


### Assess performance in training set --------------------------------------

collect_metrics(xgb_tuned_g9) %>%
  filter(penalty == select_best(xgb_tuned_g9, metric = "rmse")$penalty)


### Evaluate results --------------------------------------------------------

xgb_fit_g9 <-
  xgb_wf_g9 %>%
  finalize_workflow(select_best(xgb_tuned_g9, metric = "rmse")) %>%
  last_fit(game_split)

collect_metrics(xgb_fit_g9)

xgb_fit_g9 %>%
  extract_fit_parsnip() %>%
  vip(num_features = 20, geom = "col") +
  labs(title = "XGBoost Predictor Importance - Late Childhood Gaming Model")
