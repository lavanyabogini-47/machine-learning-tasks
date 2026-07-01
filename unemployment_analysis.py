import pandas as pd
import matplotlib.pyplot as plt

# 🔹 Step 1: Load Dataset
df = pd.read_csv("Unemployment in India.csv")

# 🔹 Step 2: Clean Column Names (remove spaces)
df.columns = df.columns.str.strip()

# 🔹 Step 3: Check Columns (optional)
print("Columns in dataset:\n", df.columns)

# 🔹 Step 4: Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# 🔹 Step 5: Sort Data
df = df.sort_values(by='Date')

# 🔹 Step 6: Basic Info
print("\nDataset Info:\n")
print(df.describe())

# 🔹 Step 7: Plot Overall Unemployment Trend
plt.figure()
plt.plot(df['Date'], df['Estimated Unemployment Rate (%)'])
plt.title("Unemployment Rate Over Time")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.show()

# 🔹 Step 8: COVID-19 Impact (2020)
covid_data = df[df['Date'].dt.year == 2020]

plt.figure()
plt.plot(covid_data['Date'], covid_data['Estimated Unemployment Rate (%)'])
plt.title("Unemployment Rate During COVID-19 (2020)")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.show()

# 🔹 Step 9: Year-wise Average
df['Year'] = df['Date'].dt.year
yearly_avg = df.groupby('Year')['Estimated Unemployment Rate (%)'].mean()

plt.figure()
yearly_avg.plot(kind='bar')
plt.title("Average Unemployment Rate per Year")
plt.xlabel("Year")
plt.ylabel("Average Rate (%)")
plt.show()