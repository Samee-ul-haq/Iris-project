import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

iris=load_iris()
df=pd.DataFrame(iris.data,columns=iris.feature_names)

df['species']=iris.target
sns.set_theme()

# sns.scatterplot(data=df,x='petal length (cm)',y='petal width (cm)',hue='species')
# plt.show()
X=df.drop(columns='species')
y=df['species']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)

model=KNeighborsClassifier(5)
model.fit(X_train,y_train)

X_test=scaler.transform(X_test)
acc=model.score(X_test,y_test)
print("accuracy",acc)

predictions=model.predict(X_test)
cm = confusion_matrix(y_test, predictions)

#Visualize it
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot()
plt.show()