# EDA Script for Fraud Detection
# Requires: install.packages(c("data.table", "ggplot2"))

library(data.table)
library(ggplot2)

# Load Data (Assuming CSVs are in ../data)
# Note: R might need absolute path or correct working dir
data_dir <- "../data"
train_trans <- fread(file.path(data_dir, "train_transaction.csv"), nrows=50000)

# Basic Stats
print("Transaction Amount Summary:")
print(summary(train_trans$TransactionAmt))

# Fraud vs Non-Fraud Amount
ggplot(train_trans, aes(x=TransactionAmt, fill=factor(isFraud))) +
  geom_histogram(bins=50) +
  scale_x_log10() +
  labs(title="Transaction Amount Distribution (Log Scale)", x="Amount", fill="Fraud") +
  theme_minimal()

print("EDA Script Completed.")
