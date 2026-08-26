import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('documents/output.csv').head(30)

plt.plot(df.index, df['median_house_value'])
plt.plot(df.index, df['median_house_value_predict'])
plt.fill_between(x = df.index, y1 = df['median_house_value'],
                y2 = df['median_house_value_predict'],
                where= (df['median_house_value'] > df['median_house_value_predict']),
                color = 'grey', interpolate= True
                )
plt.fill_between(x = df.index, y1 = df['median_house_value'],
                y2 = df['median_house_value_predict'],
                where= (df['median_house_value'] < df['median_house_value_predict']),
                color = 'm', interpolate= True
                )
plt.show()