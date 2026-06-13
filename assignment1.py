import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Q1. Load the dataset and display the first five records.
df = pd.read_csv("Dataset.csv")
print(df.head())

# Q2. Determine the number of rows and columns in the dataset. 
rows, columns = df.shape
print("Rows:", rows)
print("Columns:", columns)

# Q3. Display all column names.
print(df.columns)

# Q4. Identify numerical and categorical features.
numerical = df.select_dtypes(include=['int64','float64']).columns
categorical = df.select_dtypes(include=['object']).columns
print("Numerical Features:")
print(numerical)
print("Categorical Features:")
print(categorical)

# Q5. Check whether the dataset contains missing values.
print(df.isnull().sum())

# Q6. Calculate the average age of users.
average_age = df["Age"].mean()
print("Average Age:", average_age)

# Q7. Determine the average watch hours per week. 
avg_watch = df["WatchHoursPerWeek"].mean()
print("Average Watch Hours:", avg_watch)

# Q8. Find the average monthly spending of users. 
avg_spend = df["MonthlySpend"].mean()
print("Average Monthly Spend:", avg_spend)

# Q9. Count the number of users in each subscription category. 
subscription_count = df["SubscriptionType"].value_counts()
print(subscription_count)

# Q10. Determine the percentage of users who renewed their subscriptions. 
renew_percentage = (
    df["SubscriptionRenewed"]
    .value_counts(normalize=True)
    ["Yes"] * 100
)
print("Renewal Percentage:", renew_percentage)

# Q11. Convert categorical features into numerical form.
encoder = LabelEncoder()
for column in df.select_dtypes(include="object"):
    df[column] = encoder.fit_transform(df[column])
print(df.head())

# Q12. Define the feature set (X) and target variable (y) for subscription renewal prediction.
X = df.drop("SubscriptionRenewed", axis=1)
y = df["SubscriptionRenewed"]
print(X)
print(y)

# Q13. Split the dataset into training and testing sets. 
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Q14. Train a Decision Tree model to predict whether a user will renew their subscription. 
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
print("Decision Tree trained")

# Q15. Evaluate the model using accuracy. 
dt_prediction = dt_model.predict(X_test)
accuracy = accuracy_score(
    y_test,
    dt_prediction
)
print("Accuracy:", accuracy)

# Q16. Generate and interpret the confusion matrix. 
cm = confusion_matrix(y_test,dt_prediction)
print(cm)

from sklearn.neighbors import KNeighborsClassifier

# Q17. Train a KNN classifier with K = 5.
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train,y_train)
knn_prediction = knn.predict(X_test)
print("KNN trained")

# Q18. Compare the accuracy of KNN with the Decision Tree model. 
dt_accuracy = accuracy_score(y_test,dt_prediction)
knn_accuracy = accuracy_score(y_test,knn_prediction)
print("Decision Tree Accuracy:", dt_accuracy)
print("KNN Accuracy:", knn_accuracy)

from sklearn.linear_model import LinearRegression

# Q19. Train a Linear Regression model to predict monthly spending. 
X_reg = df.drop("MonthlySpend", axis=1)
y_reg = df["MonthlySpend"]
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg,y_reg,test_size=0.2,random_state=42)
reg_model = LinearRegression()
reg_model.fit(X_train_reg,y_train_reg)
print("Linear Regression trained")

# Q20. Predict the monthly spending for a new user and interpret the result.
new_user = pd.DataFrame({
    "UserID":[751],
    "Age":[25],
    "Gender":[1],
    "SubscriptionType":[2],
    "WatchHoursPerWeek":[20],
    "DevicesUsed":[3],
    "FavoriteGenre":[1],
    "AdClicks":[5],
    "SubscriptionRenewed":[1]
})
prediction = reg_model.predict(new_user)
print("Predicted Monthly Spend:",prediction[0])