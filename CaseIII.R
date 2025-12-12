install.packages("skimr")
install.packages("ggcorrplot")
install.packages("caret")
install.packages("dplyr")
install.packages("ranger")
install.packages("randomForest")
install.packages("tidyr")
install.packages("pROC")
install.packages("ipred")
install.packages("xgboost")
install.packages("cluster")
install.packages("ggplot2")





library(skimr)
library(ggcorrplot)
library(caret)
library(dplyr)
library(ranger)
library(randomForest)
library(tidyr)
library(pROC)
library(ggplot2)
library(cluster)
library(cluster)
library(reshape2)



path = 'Mortgage.csv'
mortgage = read.csv(path)

nrow(mortgage)
#Summary Statistics
summary(mortgage)

skim(mortgage)


#----------------x---------------------------x------------------------x---------
#Removing all NAs from LTV_time

mortgage_clean = mortgage %>% filter(!(is.na(mortgage$LTV_time)))


#Checking for all 0s 
mortgage_clean %>%
  summarise(across(everything(), ~sum(.x == 0, na.rm = TRUE)))


#Checking for ids having changing balance_orig_time

changing_ids = mortgage_clean %>%
  group_by(id) %>%
  summarise(
    min_balance = min(balance_orig_time, na.rm = TRUE),
    max_balance = max(balance_orig_time, na.rm = TRUE),
    is_changing = (min_balance != max_balance)
  ) %>%
  filter(is_changing == TRUE)

changing_ids

duplicate_id = changing_ids$id

#Dropping the id that has more than a single original loan value.

mortgage_clean = mortgage_clean %>%
  filter(!(id %in% duplicate_id))




#-------------x-------------x----------------x-------------------x--------------

#Checking for outliers in LTV_orig_time

ggplot(mortgage_clean, aes(x = LTV_orig_time)) +
  geom_histogram(binwidth = 5, fill = "steelblue", color = "black", alpha = 0.8) +
  labs(
    title = "Histogram of Original Loan-to-Value (LTV_orig)",
    x = "LTV_orig",
    y = "Count"
  ) +
  theme_minimal()


#checking number of rows and ids having > 120 LTV_orig_time


LTV_violation = mortgage_clean %>% filter(LTV_orig_time >120)

#Deleting all ids having LTV_orig_time > 120
mortgage_clean = mortgage_clean %>%
  filter(!(id %in% LTV_violation$id))



ggplot(mortgage_clean, aes(x = LTV_orig_time)) +
  geom_histogram(binwidth = 5, fill = "steelblue", color = "black", alpha = 0.8) +
  labs(
    title = "Histogram of Original Loan-to-Value (LTV_orig)",
    x = "LTV_orig",
    y = "Count"
  ) +
  theme_minimal()

#---------------x---------------x-----------------x---------------x-------------

#Checking if any present loan value is greater than to its initial loan value (balance_time > balance_orig_time)

balance_violation = mortgage_clean %>% filter(balance_time > balance_orig_time)
balance_violation

#Since balance_time cannot be greater than balance_orig_time in the real life scenario, we remove all the ids having it.
mortgage_clean = mortgage_clean %>%
  filter(!(id %in% balance_violation$id))



#---------------x----------------x---------------x----------------x-------------

# #histogram of LTV_time
ggplot(mortgage_clean, aes(x = LTV_time)) +
geom_histogram(binwidth = 5, fill = "steelblue", color = "black", alpha = 0.8) +
labs(
title = "Histogram of Original Loan-to-Value (LTV_time)",
x = "LTV_time",
y = "Count"
) +
theme_minimal()




#------------x----------------x----------------x---------------------x----------\

#Fixing interest_rate_time outlier
ggplot(mortgage_clean, aes(x = interest_rate_time)) +
  geom_histogram(binwidth = 5, fill = "steelblue", color = "black", alpha = 0.8) +
  labs(
    title = "Histogram of Original Loan-to-Value (LTV_orig)",
    x = "LTV_orig",
    y = "Count"
  ) +
  theme_minimal()

#Using Precentile Capping to cap the outliers which are 37.5% interest rate

#Capping the percentile into 99th so that only most extreme outliers can be changed

Q1 = quantile(mortgage_clean$interest_rate_time, 0.25, na.rm = TRUE)
Q3 = quantile(mortgage_clean$interest_rate_time, 0.99, na.rm = TRUE)
IQR_value = Q3 - Q1

upper_limit = Q3 + 1.5 * IQR_value



mortgage_clean = mortgage_clean %>%
  mutate(interest_rate_time = case_when(
    interest_rate_time > upper_limit ~ upper_limit,
    TRUE ~ interest_rate_time
  ))


#----------x-------------------x-------------------------x---------------------x

#Keeping only one row from each id

flags = mortgage_clean %>%
  group_by(id) %>%
  summarise(
    default_ever = as.integer(any(default_time == 1, na.rm = TRUE)),
    payoff_ever  = as.integer(any(payoff_time  == 1, na.rm = TRUE)),
    # ensure last is taken after ordering by time within id
    last_status  = dplyr::last(status_time[order(time)]),
    n_obs        = dplyr::n(),
    .groups = "drop"
  )



latest = mortgage_clean %>%
  arrange(id, time) %>%
  group_by(id) %>%
  slice_tail(n = 1) %>%   # keeping the last row per id
  ungroup()



#Joining borrower-level flag back to the latest snapshot
snap = latest %>%
  select(-default_time, -payoff_time, -status_time) %>% # remove period indicators from snapshot (to avoid leakage)
  left_join(flags, by = "id")


#Final dataset for classification

mortgage_classify = select(snap, subset = -c(payoff_ever, last_status, n_obs))


#Removing time, first_time, orig_time, mat_time as time field is no longer required

mortgage_classify = mortgage_classify %>% select(-time, -orig_time, -mat_time, -first_time, -id)
View(mortgage_classify)

#------------x-------------x-------------x-------------x-----------x------------

#Checking for correlation
#Removing categorical variables and target variable for correlation matrix
mortgage_corr = subset(mortgage_classify, select = -c(REtype_CO_orig_time, REtype_PU_orig_time, REtype_SF_orig_time, investor_orig_time, default_ever))


corr_mat = cor(mortgage_corr, use = "complete.obs") #Complete Obs selects only rows with data for correlation
corr_mat

#Plotting heat map of the matrix
ggcorrplot(corr_mat, lab = TRUE, hc.order = TRUE, type = "lower",
           colors = c("red","white","blue"),
           title = "Correlation Matrix Heatmap")







#----------x--------------x-------------x--------------x-------------x----------
#Predictor Analysis
#RF method

mortgage_classify$default_ever = as.factor(mortgage_classify$default_ever)
summary(mortgage_classify)


set.seed(123)
rf_fast = ranger(
  formula = default_ever ~ .,
  data = mortgage_classify,
  num.trees = 200,        
  mtry = floor(sqrt(ncol(mortgage_classify) - 1)),
  importance = "impurity",
  probability = FALSE,
  respect.unordered.factors = TRUE,  # handle categorical factors correctly
  num.threads = parallel::detectCores()  # use all CPU cores
)
rf_fast

#Plotting the important variables

imp_variables = as.data.frame(rf_fast$variable.importance)

imp_variables = tibble::rownames_to_column(imp_variables, "Variable")

colnames(imp_variables)[2] = "Importance"

imp_variables = imp_variables %>%
  arrange(desc(Importance))

#Plotting top 10 variables
ggplot(imp_variables[1:10, ], aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_col(fill = "darkgreen") +
  coord_flip() +
  labs(
    title = "Top 10 Important Predictors",
    x = "Variables",
    y = "Mean Decrease in Gini (Importance)"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    axis.title.x = element_text(face = "bold"),
    axis.title.y = element_text(face = "bold")
  )



#--------------x------------------x-------------------x-----------------x-------
#Data Transformation

#Since balance time and balance_orig_time are highly correlated, a derived variable that captures both
#both the information is created
#Payment progress/ balance ratio : tells us how much of the loan is still unpaid


mortgage_classify = mortgage_classify %>%
  mutate(balance_ratio = balance_time / balance_orig_time)

#Now, removing balnce_time and balance_orig_time
mortgage_classify = mortgage_classify %>% select(-balance_time, -balance_orig_time)
View(mortgage_classify)

#Converting all categorical variables into factors

mortgage_classify$REtype_CO_orig_time = as.factor(mortgage_classify$REtype_CO_orig_time)
mortgage_classify$REtype_PU_orig_time = as.factor(mortgage_classify$REtype_PU_orig_time)
mortgage_classify$REtype_SF_orig_time = as.factor(mortgage_classify$REtype_SF_orig_time)
mortgage_classify$investor_orig_time = as.factor(mortgage_classify$investor_orig_time)



#-------------x------------------x-------------------x--------------------x-----

#Data Partition
set.seed(123)
Index_mortgage = createDataPartition(mortgage_classify$default_ever, p= 0.60, list = FALSE)
train_mortgage = mortgage_classify[Index_mortgage,]
validate_mortgage = mortgage_classify[-Index_mortgage,]

#Splitting again into test and validation
Index_val = createDataPartition(validate_mortgage$default_ever, p = 0.50, list = FALSE)
validation_mortgage = validate_mortgage[Index_val,]
test_mortgage = validate_mortgage[-Index_val,]

nrow(train_mortgage)
nrow(test_mortgage)
nrow(validation_mortgage)

#-------------x-------------------x-------------------x---------------------x---
#Scaling data

preproc = preProcess(train_mortgage, method = c("center", "scale"))
train_scaled = predict(preproc, train_mortgage)

#scaling holdout and test data on the same scale as training using training data mean and sd
validation_scaled = predict(preproc,validation_mortgage )
test_scaled = predict(preproc, test_mortgage)

View(train_scaled)


#-----------------x-----------------x------------------x------------------x-----
#Fitting Logistic Model

glm_mortgage = glm(default_ever ~., data = train_scaled, family = binomial)
glm_mortgage

#prediction in Logistic Model
glm_predict = predict(glm_mortgage, validation_scaled, type = "response")
glm_predict = ifelse(glm_predict >= 0.5, 1, 0)
glm_predict



confusionMatrix(as.factor(glm_predict), as.factor(validation_scaled$default_ever), positive = "1")

#Predicting again for ROC and AUC
prob_glm = predict(glm_mortgage, validation_scaled, type = "response")

roc_glm = roc(
  response  = validation_scaled$default_ever,
  predictor = prob_glm,
  levels    = c("0","1")
)
auc_glm = as.numeric(auc(roc_glm))


#--------x------------x---------------x----------------x---------------x--------
#Bagging

library(ipred)
set.seed(123)

mortgage_bag = bagging(default_ever ~ . , data=train_scaled)
mortgage_bag

bag_predict = predict(mortgage_bag, validation_scaled, type = "prob")
bag_predict

bag_predict = ifelse(bag_predict[, "1"] >= 0.5, "1", "0")
bag_predict = factor(bag_predict, levels = c("0","1"))


confusionMatrix(bag_predict, test_scaled$default_ever, positive = "1")

#Predicting again for ROC and AUC

prob_bag =predict(mortgage_bag, validation_scaled, type = "prob")[, "1"]

roc_bag = roc(
  response  = validation_scaled$default_ever,
  predictor = prob_bag,
  levels    = c("0","1")
)
auc_bag = as.numeric(auc(roc_bag))


#------------------x------------------x------------------x-----------------x----

#Fitting random forest
mortgage_rf = randomForest(as.factor(default_ever) ~., data = train_scaled)
mortgage_rf$importance

rf_predict = predict(mortgage_rf, validation_scaled, type = "response")
rf_predict

rf_predict_test = predict(mortgage_rf, test_scaled, type = "response")
rf_predict_test

confusionMatrix(as.factor(rf_predict), as.factor(validation_scaled$default_ever), positive = "1")

confusionMatrix(as.factor(rf_predict_test), as.factor(test_scaled$default_ever), positive = "1")

#Predicting again for ROC and AUC

prob_rf = predict(mortgage_rf, validation_scaled, type = "prob")[, "1"]

roc_rf = roc(
  response  = validation_scaled$default_ever,
  predictor = prob_rf,
  levels    = c("0","1")
)
auc_rf =  as.numeric(auc(roc_rf))




#------------x------------------x-----------------x--------------x--------------

#XG Boost

library(xgboost)


train_xgb   = train_scaled
validation_xgb = validation_scaled
test_xgb    = test_scaled

y_train   = as.numeric(as.character(train_xgb$default_ever))
y_validation = as.numeric(as.character(validation_xgb$default_ever))
y_test    = as.numeric(as.character(test_xgb$default_ever))

x_train   = model.matrix(default_ever ~ . , data = train_xgb)[, -1]
x_validation = model.matrix(default_ever ~ . , data = validation_xgb)[, -1]
x_test    = model.matrix(default_ever ~ . , data = test_xgb)[, -1]

#Creating XGBoost DMatrix objects

dtrain   = xgb.DMatrix(data = x_train,   label = y_train)
dvalidation = xgb.DMatrix(data = x_validation, label = y_validation)
dtest    = xgb.DMatrix(data = x_test,    label = y_test)

#Handling class imbalance using scale_pos_weight

n_neg = sum(y_train == 0)
n_pos = sum(y_train == 1)
scale_pos = n_neg / n_pos  # weight for positive (default) class

scale_pos

#Parameters
params = list(
  objective        = "binary:logistic",  # binary classification
  eval_metric      = "auc",              # AUC for evaluation
  eta              = 0.05,               
  max_depth        = 4,                  
  subsample        = 0.8,                
  colsample_bytree = 0.8,                
  min_child_weight = 10,                 # node minimum weight
  scale_pos_weight = scale_pos           # handle class imbalance
)

set.seed(123)

watchlist = list(
  train   = dtrain,
  holdout = dvalidation
)


xgb_fit = xgb.train(
  params              = params,
  data                = dtrain,
  nrounds             = 1000,          
  watchlist           = watchlist,
  early_stopping_rounds = 30,          # stop if no improvement
  print_every_n       = 50
)

xgb_fit$best_iteration

predict_xgb = predict(xgb_fit, newdata = dvalidation, iteration_range = xgb_fit$best_iteration)
predict_xgb

#ROc and AUC

library(pROC)

roc_holdout_xgb = roc(response = validation_xgb$default_ever,
                predictor = predict_xgb,
                levels = c("0","1"))

auc_holdout_xgb = as.numeric(auc(roc_holdout_xgb))


best_holdout_xgb = coords(roc_holdout_xgb, x = "best", best.method = "youden")
cutoff_xgb = as.numeric(best_holdout_xgb["threshold"])

cat(sprintf("XGBoost Holdout AUC = %.4f | chosen cutoff = %.4f\n",
            auc_holdout_xgb, cutoff_xgb))

pred_holdout_xgb = factor(ifelse(predict_xgb >= cutoff_xgb, "1", "0"), levels = c("0","1"))

confusionMatrix(pred_holdout_xgb,validation_xgb$default_ever,positive = "1")

#Test accuracy
predict_test_xgb = predict(xgb_fit, newdata = dtest, iteration_range = xgb_fit$best_iteration)
predict_test_xgb

roc_test_xgb = roc(response = test_xgb$default_ever,
                      predictor = predict_test_xgb,
                      levels = c("0","1"))

auc_test_xgb = as.numeric(auc(roc_test_xgb))


best_test_xgb = coords(roc_test_xgb, x = "best", best.method = "youden")
cutoff_xgb_test = as.numeric(best_test_xgb["threshold"])

cat(sprintf("XGBoost Test AUC = %.4f | chosen cutoff = %.4f\n",
            auc_test_xgb, cutoff_xgb_test))

pred_test_xgb = factor(ifelse(predict_test_xgb >= cutoff_xgb, "1", "0"), levels = c("0","1"))

confusionMatrix(pred_test_xgb,test_xgb$default_ever,positive = "1")



test_results = data.frame(
  actual = test_xgb$default_ever,               # true labels (factor "0"/"1")
  prob   = as.numeric(predict_test_xgb)         # predicted probability of default
)

test_results$pred = factor(
  ifelse(test_results$prob >= cutoff_xgb_test, "1", "0"),
  levels = c("0","1")
)

# Mark which predictions are correct vs wrong
test_results$error_flag = ifelse(test_results$pred == test_results$actual,
                                  "Correct", "Error")
table(test_results$error_flag)


ggplot(test_results, aes(x = prob, fill = actual)) +
  geom_density(alpha = 0.45) +
  scale_fill_manual(values = c("0" = "#1f77b4",   # Blue
                               "1" = "#ff7f0e")) + # Orange
  geom_vline(xintercept = cutoff_xgb_test, linetype = "dashed", color = "black") +
  labs(
    title = "XGBoost Test Set: Probability Distributions by Actual Class",
    x = "Predicted Probability of Default",
    y = "Density",
    fill = "Actual Default"
  ) +
  theme_minimal(base_size = 14)
#--------x-------------x----------------x-------------------x----------------x--
#AUC of all the models
auc_results = data.frame(
  Model = c("Logistic Regression", "Bagging", "Random Forest", "XGBoost"),
  AUC   = c(auc_glm, auc_bag, auc_rf, auc_holdout_xgb)
)




print(auc_results)

#ROC curve

plot(roc_glm, col = "blue",  lwd = 3, main = "ROC Curves for Classification Models")
plot(roc_bag, col = "red",   lwd = 3, add = TRUE)
plot(roc_rf,  col = "green", lwd = 3, add = TRUE)
plot(roc_holdout_xgb, col = "purple",lwd = 3, add = TRUE)

legend("bottomright",
       legend = c(
         paste0("Logistic (AUC=", round(auc(roc_glm), 3), ")"),
         paste0("Bagging (AUC=",  round(auc(roc_bag), 3), ")"),
         paste0("Random Forest (AUC=", round(auc(roc_rf), 3), ")"),
         paste0("XGBoost (AUC=", round(auc(roc_holdout_xgb), 3), ")")
       ),
       col = c("blue","red","green","purple"),
       lwd = 3,
       cex = 0.9)


#---------x-------------x---------------x------------------x---------------x----

#Unsupervised Learning Data Prep

#Removing default ever
mortgage_cluster = mortgage_classify %>%
  select(-default_ever)

str(mortgage_cluster)

#Checking top variables again using the random forest model we constructed

imp_variables_cluster = as.data.frame(mortgage_rf$importance)

imp_variables_cluster = tibble::rownames_to_column(imp_variables_cluster, "Variable")
View(imp_variables_cluster)

#Arrainging variables in descending order

imp_variables_cluster = imp_variables_cluster %>%
  arrange(desc(MeanDecreaseGini))


#Using top 8 variables that we got earlier

top_vars =  imp_variables_cluster$Variable[1:8]
top_vars

mortgage_cluster = mortgage_cluster %>%
  select(all_of(top_vars))
View(mortgage_cluster)


#Scaling the data using z-score 

cluster_scaled = scale(mortgage_cluster)

summary(cluster_scaled)
View(cluster_scaled)



#-----------------x-----------------------x---------------------x---------------

#K_means clustering

set.seed(123)

k_mean = kmeans(cluster_scaled, centers = 2)
table(k_mean$cluster)


#Shilouette on 5000 rows so that memory doesnt overload

n = 5000
idx_sample = sample(seq_len(nrow(cluster_scaled)), size = n)

sample   = cluster_scaled[idx_sample, ]
clust_sample = k_mean$cluster[idx_sample]

# Distance matrix on the sample only
dist_sample = dist(sample)

sil= silhouette(clust_sample, dist_sample)

summary(sil)

plot(sil,
     main = "Silhouette Plot (k-means on 8 variables, sample)",
     border = NA)

#Finding best k value

set.seed(123)
k = 2:20
sil_mean = numeric(length(k)) 

for (i in seq_along(k)){
  k_i = k[i]
  km_i = kmeans(cluster_scaled, centers = k_i)
  clust_sample_i = km_i$cluster[idx_sample]
  sil_i = silhouette(clust_sample_i, dist_sample)
  sil_mean[i] = mean(sil_i[, 3])
  
}

plot(k, sil_mean, type = "b",
     xlab = "Number of clusters",
     ylab = "Average silhouette width",
     main = "Silhouette vs k)")

#Taking k = 3

kmeans_final = kmeans(cluster_scaled, centers = 3)
kmeans_final$size

clust_final = kmeans_final$cluster[idx_sample]
sil_final = silhouette(clust_final, dist_sample)

summary(sil_final)

palette(c("tomato", "orchid", "seagreen4"))
plot(sil_final,
     main = "Silhouette Plot)",
     border = NA,
     col = palette())


#---------------x----------------------x----------------------x-----------------

#Hierrarchial CLustering

set.seed(123)
ward_mortgage = hclust(dist_sample, method = "ward.D2", )
plot(ward_mortgage,
     labels = FALSE,
     main = "Hierarchical Clustering Dendrogram (Ward)",
     xlab = "",
     sub  = "")

#Cutting tree into clusters
mortgage_hc2 = cutree(ward_mortgage, k=2)
mortgage_hc3 = cutree(ward_mortgage, k=3)
table(mortgage_hc3)

sil_hc2 = silhouette(mortgage_hc2, dist_sample)
sil_hc3 = silhouette(mortgage_hc3, dist_sample)

summary(sil_hc2)
summary(sil_hc3)

plot(sil_hc2, main = "Silhouette (HC, k=2)", border = NA)
plot(sil_hc3, main = "Silhouette (HC, k=3)", border = NA, col = palette())

#-------------x---------------------x-------------------------x-----------------
#CLARA(Clustering Large Applications)

clara_mortgage = clara(cluster_scaled, k = 3)
clara_mortgage$silinfo$avg.width

#plot(clara_mortgage)

cluster_clara = clara_mortgage$clustering

table(cluster_clara)

clara_centers = aggregate(cluster_scaled,
                           by = list(cluster = cluster_clara),
                           FUN = mean)
clara_centers

# put cluster numbers as rownames and drop the "cluster" column
rownames(clara_centers) = paste0("Cluster ", clara_centers$cluster)
clara_centers = as.matrix(clara_centers[, -1])
clara_centers


par(mfrow = c(1, 1), mar = c(4, 4, 4, 2))

# adjust number of colors to number of variables
myColors = c("blue", "red", "green", "orange",
              "black", "purple", "yellow", "pink")[1:ncol(clara_centers)]

barplot(t(clara_centers),
        beside = TRUE,
        xlab = "Cluster",
        ylab = "Value",
        col  = myColors)

legend("bottomright",
       ncol   = 2,
       legend = colnames(clara_centers),
       fill   = myColors)


cluster_results = mortgage_classify %>%
  select(all_of(top_vars), default_ever) %>%
  mutate(Cluster = factor(clara_mortgage$clustering))

default_by_cluster = cluster_results %>%
  group_by(Cluster) %>%
  summarise(default_rate = mean(default_ever == "1"), n = n())
colnames(default_by_cluster) = c("Cluster", "Default Rate", "Number of Observation")


