from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

import pandas as pd
iris_data=load_iris()
df=pd.DataFrame(data=iris_data.data,columns=iris_data.feature_names)
x = iris_data.data
y = iris_data.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model= DecisionTreeClassifier()
model.fit(x_train,y_train)
predictions=model.predict(x_test)
print(predictions)
print(y_test)

score=accuracy_score(y_test,predictions)
print(f"Model Accuracy:{score*100:.2f}%")

#testing with real data
s_length=float(input("Enter Sepal length: "))
s_width =float(input("Enter the Sepal width: "))
p_length=float(input("Enter the Petal length: "))
p_width=float(input("Enter the petal length: "))

user_input=[[s_length,s_width,p_length,p_width]]

predict_input=model.predict(user_input)
print(iris_data.target_names)
flower_name =iris_data.target_names[predict_input[0]]
print(f"The model predicted the flower {flower_name}")

print("model training completed by")