import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('documents/output.csv').head(50)

plt.plot(df.index, df['median_house_value'], color = 'g')
plt.plot(df.index, df['median_house_value_predict'], color = 'blue')

plt.show()