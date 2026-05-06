import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
dataset = pd.read_csv(r"C:\Users\Suresh Kunala\Downloads\Salary_Data.csv")
dataset
print("Dataset shape:",dataset .shape)

x = dataset.iloc[:,:-1]
y = dataset.iloc[:,-1]

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, train_size = 0.2, random_state=0)

from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train, y_train)


y_pred = regressor.predict(x_test)
print(y_pred)

comparison = pd.DataFrame({'Actual': y_test, 'Predicted' : y_pred})
print(comparison)

plt.scatter(x_test, y_test, color = 'red')
plt.plot(x_train,regressor.predict(x_train),color = 'blue')
plt.title('Salary vs Experience(Test set)')
plt.xlabel('Years of Exerience')
plt.ylabel('Salary')
plt.show()


model_coef = regressor.coef_
print(model_coef)

model_const = regressor.intercept_
print(model_const)

y_12 = model_coef*12 + model_const
print(y_12)

y_20 = model_coef*20 + model_const
print(y_20)

dataset.mean()  # mean
dataset['Salary'].mean()

dataset.median()

dataset['Salary'].mode()   #mode

dataset.var()

dataset['Salary'].var()

dataset.std()
dataset['Salary'].std()

from scipy.stats import variation

variation(dataset.values)  # coef of variations
variation(dataset['Salary'])

dataset.corr()
dataset["Salary"].corr(dataset["YearsExperience"])

dataset.skew()  #This will give skewness of entire frame
dataset['Salary'].skew()

dataset.sem()    #sem -->  standard error (used to test)
dataset['Salary'].sem()

import scipy.stats as stats

dataset.apply(stats.zscore)

stats.zscore(dataset['Salary'])


y_mean = np.mean(y)

# SSR
ssr = np.sum((y_pred-y_mean**2))
print(ssr)

#SSE
y = y[0:6]
sse = np.sum((y-y_pred)**2)
print(sse)


mean_total = np.mean(dataset.values)
sst = np.sum((dataset.values-mean_total)**2)
print(sst)


bias = regressor.score(x_train, y_train)
print(bias)

variance = regressor.score(x_test, y_test)
print(variance)
