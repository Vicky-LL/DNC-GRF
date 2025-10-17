library(grf)
library(randomForest)
library(dplyr)
library(ggplot2)
library(gam)
library(AER)
library(DynTxRegime)
library(tidyr)
expit <- function(x) exp(x) / (1 + exp(x))
n <- 1000
iter <- 10

opt_nc_train <- rep(NA, iter); opt_nc_test <- rep(NA, iter)
Vd_true_train <- rep(NA, iter); Vd_true_test <- rep(NA, iter)
Vd_est_nc_train <- rep(NA, iter); Vd_est_nc_test <- rep(NA, iter)
mse_nc_train <- rep(NA, iter); mse_nc_test <- rep(NA, iter)

num_cores <- parallel::detectCores()

for (j in 1:iter) {
  
  ############################### training data ##############################
  
  U <- rnorm(n)
  X1 <- rnorm(n)
  X2 <- rnorm(n)
  X3 <- rnorm(n)
  X4 <- rnorm(n)
  X5 <- rnorm(n)
  IV <- rbinom(n = n, size = 1, prob = expit(0.5*X2 + X3))
  W <- 0.5 + X1 + X2^2 + 3*U + rnorm(n) # NCO
  Z <- 0.5 + X3*X4 + 4.5*U + rnorm(n) # NCE
  A <- rbinom(n = n, size = 1, prob = expit(X1 * X2 + 2*U))
  # A <- rbinom(n = n, size = 1, prob = expit(X1 * X2))
  tau_true <- 1.5+3*X1-2*X2
  # tau_true <- -0.5+3*X1-2*X2*X3
  
  Y <- 2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*A + 2*U + rnorm(n)
  # Y <- 2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*A + rnorm(n)
  
  d_opt <- ifelse(tau_true > 0, 1, 0)
  data_train <- as.data.frame(cbind(U,X1,X2,X3,X4,X5,W,Z,A,Y,IV))
  Vd_true_train[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_opt + 2*U + rnorm(n))
  # Vd_true_train[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_opt + rnorm(n))
  
  #######################################
  ############## grf + NC ###############
  #######################################
  
  X_mat <- data.frame(X1 = data_train$X1, X2 = data_train$X2, X3 = data_train$X3, X4 = data_train$X4, X5 = data_train$X5)
  
  K <- 5
  folds <- cut(seq(1, n), breaks = K, labels = FALSE)
  
  Y_tilde <- numeric(n); A_tilde <- numeric(n)
  W_tilde <- numeric(n); Z_tilde <- numeric(n)
  
  for (k in 1:K) {
    train_idx <- which(folds != k)
    predict_idx <- which(folds == k)
    X_train <- X_mat[train_idx, ]
    X_predict <- X_mat[predict_idx, ]
    
    model_Y <- regression_forest(X_train, Y[train_idx],tune.parameters = "all", num.threads = num_cores)
    model_A <- regression_forest(X_train, A[train_idx],tune.parameters = "all", num.threads = num_cores)
    model_W <- regression_forest(X_train, W[train_idx],tune.parameters = "all", num.threads = num_cores)
    model_Z <- regression_forest(X_train, Z[train_idx],tune.parameters = "all", num.threads = num_cores)
    
    Y_tilde[predict_idx] <- Y[predict_idx] - predict(model_Y, X_predict)$predictions
    A_tilde[predict_idx] <- A[predict_idx] - predict(model_A, X_predict)$predictions
    W_tilde[predict_idx] <- W[predict_idx] - predict(model_W, X_predict)$predictions
    Z_tilde[predict_idx] <- Z[predict_idx] - predict(model_Z, X_predict)$predictions
  }
  
  # estimate b(x)
  bx <- numeric(n)
  
  for (k in 1:K) {
    train_idx <- which(folds != k)
    predict_idx <- which(folds == k)
    X_train <- X_mat[train_idx, ]
    X_predict <- X_mat[predict_idx, ]
    
    model_bx <- instrumental_forest(
      X=X_train, Y=A_tilde[train_idx], W=Z[train_idx],Z=W[train_idx],
      tune.parameters = "all", num.threads = num_cores)
    bx[predict_idx] <- predict(model_bx, X_predict)$predictions
  }
  
  # estimate gamma
  V_Y <- numeric(n); V_W <- numeric(n)
  
  for (k in 1:K) {
    train_idx <- which(folds != k)
    predict_idx <- which(folds == k)
    X_train <- X_mat[train_idx, ]
    X_predict <- X_mat[predict_idx, ]
    
    model_V_Y <- causal_forest(
      X_train, Y_tilde[train_idx],A_tilde[train_idx],tune.parameters = "all", 
      num.threads = num_cores)
    model_V_W <- causal_forest(
      X_train, W_tilde[train_idx],A_tilde[train_idx],tune.parameters = "all", 
      num.threads = num_cores)
    
    V_Y[predict_idx] <- Y_tilde[predict_idx] - predict(model_V_Y, X_predict)$predictions
    V_W[predict_idx] <- W_tilde[predict_idx] - predict(model_V_W, X_predict)$predictions
  } 
  
  gamma_model <- ivreg(V_Y~V_W|Z_tilde)
  gamma_hat <- coef(gamma_model)['V_W']
  
  Y_res <- Y_tilde - gamma_hat*W_tilde
  # estimate theta(X)
  iv <- A_tilde - bx*Z_tilde
  cate_forest <- instrumental_forest(
    X=X_mat, Y=Y_res, W=A_tilde, Z=iv,
    tune.parameters = "all"
  )
  cate_nc_pre <- predict(cate_forest, newdata = X_mat)
  cate_nc <- cate_nc_pre$predictions
  
  mse_nc_train[j] <- mean((cate_nc - tau_true)^2, na.rm = TRUE)
  d_est_nc <- ifelse(cate_nc>0,1,0)
  
  opt_nc_train[j] <- mean(d_est_nc == d_opt)
  Vd_est_nc_train[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_est_nc + 2*U + rnorm(n))
  # Vd_est_nc_train[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_est_nc + rnorm(n))
  

  ############################### test data ##############################
  
  set.seed(10000+j)
  U <- rnorm(n)
  X1 <- rnorm(n)
  X2 <- rnorm(n)
  X3 <- rnorm(n)
  X4 <- rnorm(n)
  X5 <- rnorm(n)
  W <- 0.5 + X1 + X2^2 + 3*U + rnorm(n) # NCO
  Z <- 0.5 + X3*X4 + 4.5*U + rnorm(n) # NCE
  A <- rbinom(n = n, size = 1, prob = expit(X1 * X2 + 2*U))
  # A <- rbinom(n = n, size = 1, prob = expit(X1 * X2))
  tau_true <- 1.5+3*X1-2*X2
  # tau_true <- -0.5+3*X1-2*X2*X3
  
  Y <- 2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*A + 2*U + rnorm(n)
  # Y <- 2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*A + rnorm(n)
  
  d_opt <- ifelse(tau_true > 0, 1, 0)
  data_test <- as.data.frame(cbind(U,X1,X2,X3,X4,X5,W,Z,A,Y))
  Vd_true_test[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_opt + 2*U + rnorm(n))
  # Vd_true_test[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_opt + rnorm(n))

  
  X_mat <- data.frame(X1 = data_test$X1, X2 = data_test$X2, X3 = data_test$X3, X4 = data_test$X4, X5 = data_test$X5)
  
  
  cate_nc_pre <- predict(cate_forest, newdata = X_mat)
  cate_nc <- cate_nc_pre$predictions
  
  mse_nc_test[j] <- mean((cate_nc - tau_true)^2, na.rm = TRUE)
  d_est_nc <- ifelse(cate_nc>0,1,0)
  
  opt_nc_test[j] <- mean(d_est_nc == d_opt)
  Vd_est_nc_test[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_est_nc + 2*U + rnorm(n))
  # Vd_est_nc_test[j] <- mean(2.5+X1*X2+0.5*X4^2+0.5*X5^2 + tau_true*d_est_nc + rnorm(n))

  
  print(j)
}

summary(opt_nc_train); sd(opt_nc_train)
summary(opt_nc_test); sd(opt_nc_test)
summary(Vd_true_train); sd(Vd_true_train)
summary(Vd_true_test); sd(Vd_true_test)
summary(Vd_est_nc_train); sd(Vd_est_nc_train)
summary(Vd_est_nc_test); sd(Vd_est_nc_test)
summary(mse_nc_train); sd(mse_nc_train)
summary(mse_nc_test); sd(mse_nc_test)