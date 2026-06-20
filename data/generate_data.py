import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

start_date = datetime(2018, 1, 2)
end_date = datetime(2024, 12, 31)
dates = pd.bdate_range(start=start_date, end=end_date)
n_days = len(dates)

assets = {
    'gold': {'start_price': 280, 'ann_return': 0.08, 'ann_vol': 0.15},
    'silver': {'start_price': 3500, 'ann_return': 0.05, 'ann_vol': 0.25},
    'bond': {'start_price': 100, 'ann_return': 0.04, 'ann_vol': 0.04},
    'cash': {'start_price': 1, 'ann_return': 0.02, 'ann_vol': 0.003},
}

corr_matrix = np.array([
    [1.0, 0.85, -0.15, -0.05],
    [0.85, 1.0, -0.10, -0.02],
    [-0.15, -0.10, 1.0, 0.3],
    [-0.05, -0.02, 0.3, 1.0],
])

vols = np.array([v['ann_vol'] for v in assets.values()])
cov_matrix = np.outer(vols, vols) * corr_matrix

mean_returns = np.array([v['ann_return'] for v in assets.values()])

daily_returns = np.random.multivariate_normal(
    mean=mean_returns / 252,
    cov=cov_matrix / 252,
    size=n_days
)

t = np.arange(n_days)
years = t / 252

gold_cycle = 0.15 * np.sin(2 * np.pi * years / 4)
silver_cycle = 0.25 * np.sin(2 * np.pi * years / 3.5)
bond_cycle = 0.03 * np.sin(2 * np.pi * years / 5)

daily_returns[:, 0] += (gold_cycle / 252) * 0.3
daily_returns[:, 1] += (silver_cycle / 252) * 0.3
daily_returns[:, 2] += (bond_cycle / 252) * 0.2

covid_start = int(2.1 * 252)
covid_end = covid_start + int(0.3 * 252)
daily_returns[covid_start:covid_end, 0] -= 0.004
daily_returns[covid_start:covid_end, 1] -= 0.008
daily_returns[covid_start:covid_end, 2] += 0.001

post_covid = covid_end
post_covid_end = post_covid + int(1.0 * 252)
daily_returns[post_covid:post_covid_end, 0] += 0.003
daily_returns[post_covid:post_covid_end, 1] += 0.005
daily_returns[post_covid:post_covid_end, 2] -= 0.0005

rate_hike_start = int(4.2 * 252)
rate_hike_end = rate_hike_start + int(1.0 * 252)
daily_returns[rate_hike_start:rate_hike_end, 2] -= 0.0008

prices = {}
for i, (name, info) in enumerate(assets.items()):
    price_series = info['start_price'] * np.cumprod(1 + daily_returns[:, i])
    prices[name] = np.round(price_series, 4)

df = pd.DataFrame(prices, index=dates)
df.index.name = 'date'

output_path = r'e:\solo2\projects\t26\data\prices.csv'
df.to_csv(output_path, encoding='utf-8-sig')

print(f'Generated {n_days} trading days from {start_date.date()} to {end_date.date()}')
print(f'Saved to {output_path}')
print('\nFirst 5 rows:')
print(df.head())
print('\nLast 5 rows:')
print(df.tail())
print('\nTotal return per asset:')
for col in df.columns:
    total_ret = df[col].iloc[-1] / df[col].iloc[0] - 1
    print(f'  {col}: {total_ret:.2%}')
