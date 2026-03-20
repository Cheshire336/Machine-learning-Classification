library(ggplot2)
library(dplyr)
library(tidyr)
library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)
library(pROC)

set.seed(123)

# setwd("C:/Users/Administrator/Desktop/machine learning")

d <- read.csv("telecom.csv")

d <- d %>% drop_na(TotalCharges)

d$Churn <- factor(d$Churn, levels = c("No","Yes"))

d <- d %>% mutate(across(where(is.character), as.factor))

ix <- createDataPartition(d$Churn, p = 0.8, list = FALSE)

tr <- d[ix,]
te <- d[-ix,]

m1 <- glm(Churn ~ ., data = tr, family = binomial)

p1 <- predict(m1, newdata = te, type = "response")
y1 <- ifelse(p1 > 0.5, "Yes", "No")
y1 <- factor(y1, levels = c("No","Yes"))

m2 <- rpart(Churn ~ ., data = tr, method = "class")

p2 <- predict(m2, newdata = te, type = "prob")[,"Yes"]
y2 <- predict(m2, newdata = te, type = "class")

m3 <- randomForest(Churn ~ ., data = tr, ntree = 300, importance = TRUE)

p3 <- predict(m3, newdata = te, type = "prob")[,"Yes"]
y3 <- predict(m3, newdata = te, type = "class")

cat("\nlogistic\n")
print(confusionMatrix(y1, te$Churn, positive = "Yes"))

cat("\ntree\n")
print(confusionMatrix(y2, te$Churn, positive = "Yes"))

cat("\nrf\n")
print(confusionMatrix(y3, te$Churn, positive = "Yes"))

r1 <- roc(te$Churn, p1, levels = c("No","Yes"))
r2 <- roc(te$Churn, p2, levels = c("No","Yes"))
r3 <- roc(te$Churn, p3, levels = c("No","Yes"))

cat("\nauc\n")
cat("log =", as.numeric(auc(r1)), "\n")
cat("tree =", as.numeric(auc(r2)), "\n")
cat("rf =", as.numeric(auc(r3)), "\n")

g1 <- ggplot(d, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill")

g2 <- ggplot(d, aes(x = Churn, y = tenure, fill = Churn)) +
  geom_boxplot()

g3 <- ggplot(d, aes(x = Churn, y = MonthlyCharges, fill = Churn)) +
  geom_boxplot()

print(g1)
print(g2)
print(g3)

ggsave("fig1_contract_churn.png", g1, width = 7, height = 5, dpi = 300)
ggsave("fig2_tenure_box.png", g2, width = 7, height = 5, dpi = 300)
ggsave("fig3_monthlycharges_box.png", g3, width = 7, height = 5, dpi = 300)

png("fig4_roc.png", width = 900, height = 700)
plot(r1, main = "ROC")
plot(r2, add = TRUE)
plot(r3, add = TRUE)
legend("bottomright",
       legend = c("logistic","tree","rf"),
       lty = 1)
dev.off()