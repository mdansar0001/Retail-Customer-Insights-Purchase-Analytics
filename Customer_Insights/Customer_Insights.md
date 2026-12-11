```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("customer_shopping_behavior.csv")
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Customer ID</th>
      <th>Age</th>
      <th>Gender</th>
      <th>Item Purchased</th>
      <th>Category</th>
      <th>Purchase Amount (USD)</th>
      <th>Location</th>
      <th>Size</th>
      <th>Color</th>
      <th>Season</th>
      <th>Review Rating</th>
      <th>Subscription Status</th>
      <th>Shipping Type</th>
      <th>Discount Applied</th>
      <th>Promo Code Used</th>
      <th>Previous Purchases</th>
      <th>Payment Method</th>
      <th>Frequency of Purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>55</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>53</td>
      <td>Kentucky</td>
      <td>L</td>
      <td>Gray</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>14</td>
      <td>Venmo</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>19</td>
      <td>Male</td>
      <td>Sweater</td>
      <td>Clothing</td>
      <td>64</td>
      <td>Maine</td>
      <td>L</td>
      <td>Maroon</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>2</td>
      <td>Cash</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>50</td>
      <td>Male</td>
      <td>Jeans</td>
      <td>Clothing</td>
      <td>73</td>
      <td>Massachusetts</td>
      <td>S</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>23</td>
      <td>Credit Card</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>21</td>
      <td>Male</td>
      <td>Sandals</td>
      <td>Footwear</td>
      <td>90</td>
      <td>Rhode Island</td>
      <td>M</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.5</td>
      <td>Yes</td>
      <td>Next Day Air</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>49</td>
      <td>PayPal</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>45</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>49</td>
      <td>Oregon</td>
      <td>M</td>
      <td>Turquoise</td>
      <td>Spring</td>
      <td>2.7</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>31</td>
      <td>PayPal</td>
      <td>Annually</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 3900 entries, 0 to 3899
    Data columns (total 18 columns):
     #   Column                  Non-Null Count  Dtype  
    ---  ------                  --------------  -----  
     0   Customer ID             3900 non-null   int64  
     1   Age                     3900 non-null   int64  
     2   Gender                  3900 non-null   object 
     3   Item Purchased          3900 non-null   object 
     4   Category                3900 non-null   object 
     5   Purchase Amount (USD)   3900 non-null   int64  
     6   Location                3900 non-null   object 
     7   Size                    3900 non-null   object 
     8   Color                   3900 non-null   object 
     9   Season                  3900 non-null   object 
     10  Review Rating           3863 non-null   float64
     11  Subscription Status     3900 non-null   object 
     12  Shipping Type           3900 non-null   object 
     13  Discount Applied        3900 non-null   object 
     14  Promo Code Used         3900 non-null   object 
     15  Previous Purchases      3900 non-null   int64  
     16  Payment Method          3900 non-null   object 
     17  Frequency of Purchases  3900 non-null   object 
    dtypes: float64(1), int64(4), object(13)
    memory usage: 548.6+ KB
    


```python
df.isnull().sum()
```




    Customer ID                0
    Age                        0
    Gender                     0
    Item Purchased             0
    Category                   0
    Purchase Amount (USD)      0
    Location                   0
    Size                       0
    Color                      0
    Season                     0
    Review Rating             37
    Subscription Status        0
    Shipping Type              0
    Discount Applied           0
    Promo Code Used            0
    Previous Purchases         0
    Payment Method             0
    Frequency of Purchases     0
    dtype: int64




```python
df.describe(include='all')
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Customer ID</th>
      <th>Age</th>
      <th>Gender</th>
      <th>Item Purchased</th>
      <th>Category</th>
      <th>Purchase Amount (USD)</th>
      <th>Location</th>
      <th>Size</th>
      <th>Color</th>
      <th>Season</th>
      <th>Review Rating</th>
      <th>Subscription Status</th>
      <th>Shipping Type</th>
      <th>Discount Applied</th>
      <th>Promo Code Used</th>
      <th>Previous Purchases</th>
      <th>Payment Method</th>
      <th>Frequency of Purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>3900.000000</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3863.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
    </tr>
    <tr>
      <th>unique</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>2</td>
      <td>25</td>
      <td>4</td>
      <td>NaN</td>
      <td>50</td>
      <td>4</td>
      <td>25</td>
      <td>4</td>
      <td>NaN</td>
      <td>2</td>
      <td>6</td>
      <td>2</td>
      <td>2</td>
      <td>NaN</td>
      <td>6</td>
      <td>7</td>
    </tr>
    <tr>
      <th>top</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>NaN</td>
      <td>Montana</td>
      <td>M</td>
      <td>Olive</td>
      <td>Spring</td>
      <td>NaN</td>
      <td>No</td>
      <td>Free Shipping</td>
      <td>No</td>
      <td>No</td>
      <td>NaN</td>
      <td>PayPal</td>
      <td>Every 3 Months</td>
    </tr>
    <tr>
      <th>freq</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>2652</td>
      <td>171</td>
      <td>1737</td>
      <td>NaN</td>
      <td>96</td>
      <td>1755</td>
      <td>177</td>
      <td>999</td>
      <td>NaN</td>
      <td>2847</td>
      <td>675</td>
      <td>2223</td>
      <td>2223</td>
      <td>NaN</td>
      <td>677</td>
      <td>584</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>1950.500000</td>
      <td>44.068462</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>59.764359</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.750065</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>25.351538</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1125.977353</td>
      <td>15.207589</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>23.685392</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.716983</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>14.447125</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>min</th>
      <td>1.000000</td>
      <td>18.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>20.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>2.500000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>975.750000</td>
      <td>31.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>39.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.100000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>13.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>1950.500000</td>
      <td>44.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>60.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.800000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>25.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>2925.250000</td>
      <td>57.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>81.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4.400000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>38.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>max</th>
      <td>3900.000000</td>
      <td>70.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>100.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>5.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>50.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>




```python
df["Review Rating"] = df.groupby("Category")["Review Rating"].fillna(df["Review Rating"].median())
```

    C:\Users\hp\AppData\Local\Temp\ipykernel_11488\4104611343.py:1: FutureWarning: SeriesGroupBy.fillna is deprecated and will be removed in a future version. Use obj.ffill() or obj.bfill() for forward or backward filling instead. If you want to fill with a single value, use Series.fillna instead
      df["Review Rating"] = df.groupby("Category")["Review Rating"].fillna(df["Review Rating"].median())
    


```python
df.isnull().sum()
```




    Customer ID               0
    Age                       0
    Gender                    0
    Item Purchased            0
    Category                  0
    Purchase Amount (USD)     0
    Location                  0
    Size                      0
    Color                     0
    Season                    0
    Review Rating             0
    Subscription Status       0
    Shipping Type             0
    Discount Applied          0
    Promo Code Used           0
    Previous Purchases        0
    Payment Method            0
    Frequency of Purchases    0
    dtype: int64




```python
df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Customer ID</th>
      <th>Age</th>
      <th>Gender</th>
      <th>Item Purchased</th>
      <th>Category</th>
      <th>Purchase Amount (USD)</th>
      <th>Location</th>
      <th>Size</th>
      <th>Color</th>
      <th>Season</th>
      <th>Review Rating</th>
      <th>Subscription Status</th>
      <th>Shipping Type</th>
      <th>Discount Applied</th>
      <th>Promo Code Used</th>
      <th>Previous Purchases</th>
      <th>Payment Method</th>
      <th>Frequency of Purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>55</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>53</td>
      <td>Kentucky</td>
      <td>L</td>
      <td>Gray</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>14</td>
      <td>Venmo</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>19</td>
      <td>Male</td>
      <td>Sweater</td>
      <td>Clothing</td>
      <td>64</td>
      <td>Maine</td>
      <td>L</td>
      <td>Maroon</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>2</td>
      <td>Cash</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>50</td>
      <td>Male</td>
      <td>Jeans</td>
      <td>Clothing</td>
      <td>73</td>
      <td>Massachusetts</td>
      <td>S</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>23</td>
      <td>Credit Card</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>21</td>
      <td>Male</td>
      <td>Sandals</td>
      <td>Footwear</td>
      <td>90</td>
      <td>Rhode Island</td>
      <td>M</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.5</td>
      <td>Yes</td>
      <td>Next Day Air</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>49</td>
      <td>PayPal</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>45</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>49</td>
      <td>Oregon</td>
      <td>M</td>
      <td>Turquoise</td>
      <td>Spring</td>
      <td>2.7</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>31</td>
      <td>PayPal</td>
      <td>Annually</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>3895</th>
      <td>3896</td>
      <td>40</td>
      <td>Female</td>
      <td>Hoodie</td>
      <td>Clothing</td>
      <td>28</td>
      <td>Virginia</td>
      <td>L</td>
      <td>Turquoise</td>
      <td>Summer</td>
      <td>4.2</td>
      <td>No</td>
      <td>2-Day Shipping</td>
      <td>No</td>
      <td>No</td>
      <td>32</td>
      <td>Venmo</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3896</th>
      <td>3897</td>
      <td>52</td>
      <td>Female</td>
      <td>Backpack</td>
      <td>Accessories</td>
      <td>49</td>
      <td>Iowa</td>
      <td>L</td>
      <td>White</td>
      <td>Spring</td>
      <td>4.5</td>
      <td>No</td>
      <td>Store Pickup</td>
      <td>No</td>
      <td>No</td>
      <td>41</td>
      <td>Bank Transfer</td>
      <td>Bi-Weekly</td>
    </tr>
    <tr>
      <th>3897</th>
      <td>3898</td>
      <td>46</td>
      <td>Female</td>
      <td>Belt</td>
      <td>Accessories</td>
      <td>33</td>
      <td>New Jersey</td>
      <td>L</td>
      <td>Green</td>
      <td>Spring</td>
      <td>2.9</td>
      <td>No</td>
      <td>Standard</td>
      <td>No</td>
      <td>No</td>
      <td>24</td>
      <td>Venmo</td>
      <td>Quarterly</td>
    </tr>
    <tr>
      <th>3898</th>
      <td>3899</td>
      <td>44</td>
      <td>Female</td>
      <td>Shoes</td>
      <td>Footwear</td>
      <td>77</td>
      <td>Minnesota</td>
      <td>S</td>
      <td>Brown</td>
      <td>Summer</td>
      <td>3.8</td>
      <td>No</td>
      <td>Express</td>
      <td>No</td>
      <td>No</td>
      <td>24</td>
      <td>Venmo</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3899</th>
      <td>3900</td>
      <td>52</td>
      <td>Female</td>
      <td>Handbag</td>
      <td>Accessories</td>
      <td>81</td>
      <td>California</td>
      <td>M</td>
      <td>Beige</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>No</td>
      <td>Store Pickup</td>
      <td>No</td>
      <td>No</td>
      <td>33</td>
      <td>Venmo</td>
      <td>Quarterly</td>
    </tr>
  </tbody>
</table>
<p>3900 rows × 18 columns</p>
</div>




```python
df.describe(include='all')
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Customer ID</th>
      <th>Age</th>
      <th>Gender</th>
      <th>Item Purchased</th>
      <th>Category</th>
      <th>Purchase Amount (USD)</th>
      <th>Location</th>
      <th>Size</th>
      <th>Color</th>
      <th>Season</th>
      <th>Review Rating</th>
      <th>Subscription Status</th>
      <th>Shipping Type</th>
      <th>Discount Applied</th>
      <th>Promo Code Used</th>
      <th>Previous Purchases</th>
      <th>Payment Method</th>
      <th>Frequency of Purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>3900.000000</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3863.000000</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900</td>
      <td>3900.000000</td>
      <td>3900</td>
      <td>3900</td>
    </tr>
    <tr>
      <th>unique</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>2</td>
      <td>25</td>
      <td>4</td>
      <td>NaN</td>
      <td>50</td>
      <td>4</td>
      <td>25</td>
      <td>4</td>
      <td>NaN</td>
      <td>2</td>
      <td>6</td>
      <td>2</td>
      <td>2</td>
      <td>NaN</td>
      <td>6</td>
      <td>7</td>
    </tr>
    <tr>
      <th>top</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>NaN</td>
      <td>Montana</td>
      <td>M</td>
      <td>Olive</td>
      <td>Spring</td>
      <td>NaN</td>
      <td>No</td>
      <td>Free Shipping</td>
      <td>No</td>
      <td>No</td>
      <td>NaN</td>
      <td>PayPal</td>
      <td>Every 3 Months</td>
    </tr>
    <tr>
      <th>freq</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>2652</td>
      <td>171</td>
      <td>1737</td>
      <td>NaN</td>
      <td>96</td>
      <td>1755</td>
      <td>177</td>
      <td>999</td>
      <td>NaN</td>
      <td>2847</td>
      <td>675</td>
      <td>2223</td>
      <td>2223</td>
      <td>NaN</td>
      <td>677</td>
      <td>584</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>1950.500000</td>
      <td>44.068462</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>59.764359</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.750065</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>25.351538</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1125.977353</td>
      <td>15.207589</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>23.685392</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.716983</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>14.447125</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>min</th>
      <td>1.000000</td>
      <td>18.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>20.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>2.500000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>975.750000</td>
      <td>31.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>39.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.100000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>13.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>1950.500000</td>
      <td>44.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>60.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.800000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>25.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>2925.250000</td>
      <td>57.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>81.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4.400000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>38.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>max</th>
      <td>3900.000000</td>
      <td>70.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>100.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>5.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>50.000000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace(" ","_")
df = df.rename(columns ={'purchase_amount_(usd)':'purchase_amount'})
```


```python
df.columns
```




    Index(['customer_id', 'age', 'gender', 'item_purchased', 'category',
           'purchase_amount', 'location', 'size', 'color', 'season',
           'review_rating', 'subscription_status', 'shipping_type',
           'discount_applied', 'promo_code_used', 'previous_purchases',
           'payment_method', 'frequency_of_purchases'],
          dtype='object')




```python
# create a column age_group

labels = ["young_Adult", "Adult", "Middle_Age", "Senior"]
df["age_group"] = pd.qcut(df["age"], q=4, labels = labels)
df[["age","age_group"]].head(10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>age_group</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>55</td>
      <td>Middle_Age</td>
    </tr>
    <tr>
      <th>1</th>
      <td>19</td>
      <td>young_Adult</td>
    </tr>
    <tr>
      <th>2</th>
      <td>50</td>
      <td>Middle_Age</td>
    </tr>
    <tr>
      <th>3</th>
      <td>21</td>
      <td>young_Adult</td>
    </tr>
    <tr>
      <th>4</th>
      <td>45</td>
      <td>Middle_Age</td>
    </tr>
    <tr>
      <th>5</th>
      <td>46</td>
      <td>Middle_Age</td>
    </tr>
    <tr>
      <th>6</th>
      <td>63</td>
      <td>Senior</td>
    </tr>
    <tr>
      <th>7</th>
      <td>27</td>
      <td>young_Adult</td>
    </tr>
    <tr>
      <th>8</th>
      <td>26</td>
      <td>young_Adult</td>
    </tr>
    <tr>
      <th>9</th>
      <td>57</td>
      <td>Middle_Age</td>
    </tr>
  </tbody>
</table>
</div>




```python
# create column purchase_frequency_days

frequency_mapping = {
               "Fortnightly": 14,
                "Weekly": 7,
                "Monthly": 30,
                 "Quarterly": 90,
                 "Bi-Weekly": 14,
                 "Annually":365,
                 "Every 3 Months": 90
}
df["purchase_frequency_days"] = df["frequency_of_purchases"].map(frequency_mapping)
df[["purchase_frequency_days","frequency_of_purchases"]].head(10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>purchase_frequency_days</th>
      <th>frequency_of_purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>14</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>1</th>
      <td>14</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>2</th>
      <td>7</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3</th>
      <td>7</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>4</th>
      <td>365</td>
      <td>Annually</td>
    </tr>
    <tr>
      <th>5</th>
      <td>7</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>6</th>
      <td>90</td>
      <td>Quarterly</td>
    </tr>
    <tr>
      <th>7</th>
      <td>7</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>8</th>
      <td>365</td>
      <td>Annually</td>
    </tr>
    <tr>
      <th>9</th>
      <td>90</td>
      <td>Quarterly</td>
    </tr>
  </tbody>
</table>
</div>




```python
df.head(10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>customer_id</th>
      <th>age</th>
      <th>gender</th>
      <th>item_purchased</th>
      <th>category</th>
      <th>purchase_amount</th>
      <th>location</th>
      <th>size</th>
      <th>color</th>
      <th>season</th>
      <th>review_rating</th>
      <th>subscription_status</th>
      <th>shipping_type</th>
      <th>discount_applied</th>
      <th>promo_code_used</th>
      <th>previous_purchases</th>
      <th>payment_method</th>
      <th>frequency_of_purchases</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>55</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>53</td>
      <td>Kentucky</td>
      <td>L</td>
      <td>Gray</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>14</td>
      <td>Venmo</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>19</td>
      <td>Male</td>
      <td>Sweater</td>
      <td>Clothing</td>
      <td>64</td>
      <td>Maine</td>
      <td>L</td>
      <td>Maroon</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>2</td>
      <td>Cash</td>
      <td>Fortnightly</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>50</td>
      <td>Male</td>
      <td>Jeans</td>
      <td>Clothing</td>
      <td>73</td>
      <td>Massachusetts</td>
      <td>S</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>23</td>
      <td>Credit Card</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>21</td>
      <td>Male</td>
      <td>Sandals</td>
      <td>Footwear</td>
      <td>90</td>
      <td>Rhode Island</td>
      <td>M</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.5</td>
      <td>Yes</td>
      <td>Next Day Air</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>49</td>
      <td>PayPal</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>45</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>49</td>
      <td>Oregon</td>
      <td>M</td>
      <td>Turquoise</td>
      <td>Spring</td>
      <td>2.7</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>31</td>
      <td>PayPal</td>
      <td>Annually</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>46</td>
      <td>Male</td>
      <td>Sneakers</td>
      <td>Footwear</td>
      <td>20</td>
      <td>Wyoming</td>
      <td>M</td>
      <td>White</td>
      <td>Summer</td>
      <td>2.9</td>
      <td>Yes</td>
      <td>Standard</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>14</td>
      <td>Venmo</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>63</td>
      <td>Male</td>
      <td>Shirt</td>
      <td>Clothing</td>
      <td>85</td>
      <td>Montana</td>
      <td>M</td>
      <td>Gray</td>
      <td>Fall</td>
      <td>3.2</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>49</td>
      <td>Cash</td>
      <td>Quarterly</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8</td>
      <td>27</td>
      <td>Male</td>
      <td>Shorts</td>
      <td>Clothing</td>
      <td>34</td>
      <td>Louisiana</td>
      <td>L</td>
      <td>Charcoal</td>
      <td>Winter</td>
      <td>3.2</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>19</td>
      <td>Credit Card</td>
      <td>Weekly</td>
    </tr>
    <tr>
      <th>8</th>
      <td>9</td>
      <td>26</td>
      <td>Male</td>
      <td>Coat</td>
      <td>Outerwear</td>
      <td>97</td>
      <td>West Virginia</td>
      <td>L</td>
      <td>Silver</td>
      <td>Summer</td>
      <td>2.6</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>8</td>
      <td>Venmo</td>
      <td>Annually</td>
    </tr>
    <tr>
      <th>9</th>
      <td>10</td>
      <td>57</td>
      <td>Male</td>
      <td>Handbag</td>
      <td>Accessories</td>
      <td>31</td>
      <td>Missouri</td>
      <td>M</td>
      <td>Pink</td>
      <td>Spring</td>
      <td>4.8</td>
      <td>Yes</td>
      <td>2-Day Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>4</td>
      <td>Cash</td>
      <td>Quarterly</td>
    </tr>
  </tbody>
</table>
</div>




```python
df["purchase_frequency_days"].count()
```




    np.int64(3900)




```python
df.columns
```




    Index(['customer_id', 'age', 'gender', 'item_purchased', 'category',
           'purchase_amount', 'location', 'size', 'color', 'season',
           'review_rating', 'subscription_status', 'shipping_type',
           'discount_applied', 'promo_code_used', 'previous_purchases',
           'payment_method', 'frequency_of_purchases', 'age_group',
           'purchase_frequency_days'],
          dtype='object')




```python
df[["discount_applied","promo_code_used"]].head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>discount_applied</th>
      <th>promo_code_used</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Yes</td>
      <td>Yes</td>
    </tr>
  </tbody>
</table>
</div>




```python
(df["discount_applied"]==df["promo_code_used"]).all()
```




    np.True_




```python
df=df.drop("promo_code_used",axis=1)
```


```python
df.columns
```




    Index(['customer_id', 'age', 'gender', 'item_purchased', 'category',
           'purchase_amount', 'location', 'size', 'color', 'season',
           'review_rating', 'subscription_status', 'shipping_type',
           'discount_applied', 'previous_purchases', 'payment_method',
           'frequency_of_purchases', 'age_group', 'purchase_frequency_days'],
          dtype='object')




```python
Q1 = df.select_dtypes(include=np.number).quantile(0.25)

Q3 = df.select_dtypes(include=np.number).quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = ((df.select_dtypes(include=np.number) < lower_limit) |
            (df.select_dtypes(include=np.number) > upper_limit))

print(outliers.sum())
```

    customer_id                  0
    age                          0
    purchase_amount              0
    review_rating                0
    previous_purchases           0
    purchase_frequency_days    572
    dtype: int64
    


```python
outlier_count = outliers.sum()

outlier_percentage = (
    outlier_count / len(df) * 100
)

outlier_summary = pd.DataFrame({
    'Outlier_Count': outlier_count,
    'Outlier_Percentage': outlier_percentage
})

print(outlier_summary.sort_values(
    by='Outlier_Percentage',
    ascending=False
))
```

                             Outlier_Count  Outlier_Percentage
    purchase_frequency_days            572           14.666667
    customer_id                          0            0.000000
    age                                  0            0.000000
    purchase_amount                      0            0.000000
    review_rating                        0            0.000000
    previous_purchases                   0            0.000000
    


```python
# Select numerical columns
numeric_cols = df.select_dtypes(include=np.number).columns

# Create a copy of original dataset
df_capped = df.copy()

# Apply IQR capping to each numerical column
for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - (1.5 * IQR)
    upper_limit = Q3 + (1.5 * IQR)

    # Cap outliers
    df_capped[col] = df[col].clip(
        lower=lower_limit,
        upper=upper_limit
    )

print("Outlier capping completed!")
```

    Outlier capping completed!
    


```python
# Compare original and capped values

for col in numeric_cols:

    print("\nColumn:", col)

    print("Original Minimum:", df[col].min())
    print("Original Maximum:", df[col].max())

    print("Capped Minimum:", df_capped[col].min())
    print("Capped Maximum:", df_capped[col].max())
```

    
    Column: customer_id
    Original Minimum: 1
    Original Maximum: 3900
    Capped Minimum: 1
    Capped Maximum: 3900
    
    Column: age
    Original Minimum: 18
    Original Maximum: 70
    Capped Minimum: 18
    Capped Maximum: 70
    
    Column: purchase_amount
    Original Minimum: 20
    Original Maximum: 100
    Capped Minimum: 20
    Capped Maximum: 100
    
    Column: review_rating
    Original Minimum: 2.5
    Original Maximum: 5.0
    Capped Minimum: 2.5
    Capped Maximum: 5.0
    
    Column: previous_purchases
    Original Minimum: 1
    Original Maximum: 50
    Capped Minimum: 1
    Capped Maximum: 50
    
    Column: purchase_frequency_days
    Original Minimum: 7
    Original Maximum: 365
    Capped Minimum: 7
    Capped Maximum: 204
    


```python
customer = df['shipping_type'].value_counts()

plt.bar(customer.index, customer.values,color="grey",edgecolor="black")
plt.title("purchase by shipping type",color="black")
plt.xlabel("Shipping type")
plt.ylabel("Number of Orders")
plt.xticks(color="brown")
plt.xticks(rotation=90)
plt.yticks(color="red")
plt.show()
```


    
![png](shipping_orders_by_type.png)
    



```python
location = df['location'].value_counts().head(10)

plt.bar(location.index, location.values)

plt.title("Top 10 location by purchases")
plt.xlabel("location")
plt.ylabel("Total purchases")
plt.xticks(color="brown")
plt.yticks(color="red")
plt.xticks(rotation=90)
plt.show()

```


    
![png](top_10_states_by_purchase_count.png)
    



```python
category = df['category'].value_counts().head(10)

plt.bar(category.index, category.values,color="purple",edgecolor = "black")

plt.title("Top 10 Product Categories")
plt.xlabel("Product Category")
plt.ylabel("Total Orders")
plt.xticks(color="brown")
plt.yticks(color="red")
plt.xticks(rotation=90)
plt.show()
```


    
![png](orders_by_product_category.png)
    



```python
payment = df["payment_method"].value_counts()

plt.bar(payment.index,payment.values,color="orange",edgecolor = "black")
plt.title("Payment method Analysis")
plt.xlabel("Payment method")
plt.ylabel("Number of Orders")
plt.xticks(color="brown")
plt.yticks(color="red")
plt.show()
```


    
![png](orders_by_payment_method.png)
    



```python

purchase=df.groupby("frequency_of_purchases")["purchase_amoun"].sum()
plt.plot(purchase.index,purchase.values,marker='o', linestyle='-', linewidth=2)
plt.title("purchase Analysis")
plt.xlabel("purchase_amount")
plt.ylabel("purchase by frequency_of_purchases ")
plt.xticks(color="brown")
plt.yticks(color="red")
plt.xticks(rotation=90)
plt.show()
```


    
![png](total_purchase_amount_by_frequency.png)
    



```python
review_rating =df.groupby("category")["review_rating"].mean()
plt.plot(review_rating.index,review_rating.values,marker='o', linestyle='-', linewidth=2)
plt.title("review_rating Analysis")
plt.xlabel("review_rating")
plt.ylabel("review_rating by category")
plt.xticks(color="brown")
plt.yticks(color="red")
plt.xticks(rotation=90)
plt.show()
```


    
![png](average_review_rating_by_category.png)
    



```python
shipping_type= df['shipping_type'].value_counts()

plt.pie(
    shipping_type,
    labels=shipping_type.index,
    autopct='%1.1f%%',
    startangle=90
)
plt.title('Percentage of purchases by Shipping type')
plt.show()
```


    
![png](purchase_share_by_shipping_type.png)
    



```python
plt.hist(df["purchase_frequency_days"],bins=10,edgecolor="black")
plt.title('Distribution of purchase_frequency_days')
plt.xlabel('purchase_frequency_days')
plt.ylabel('Number of purchase')
plt.show()
```


    
![png](purchase_frequency_days_distribution.png)
    



```python
plt.hist(df["previous_purchases"],bins=10,edgecolor="black")
plt.title('Distribution of previous_purchases')
plt.xlabel('previous_purchases')
plt.ylabel('Number of purchases')
plt.show()
```


    
![png](previous_purchases_distribution.png)
    



```python
plt.boxplot(df['purchase_frequency_days'].dropna())
plt.title('purchase frequency days Outliers')
plt.ylabel('purchases Days')
plt.show()
```


    
![png](purchase_frequency_days_outlier_boxplot.png)
    



```python
df['purchase_frequency_days'].quantile([0.25, 0.50, 0.75])
```




    0.25    14.0
    0.50    30.0
    0.75    90.0
    Name: purchase_frequency_days, dtype: float64




```python
plt.boxplot(df['purchase_amount'].dropna())
plt.title('purchase amount Outliers')
plt.ylabel('purchase_amount')
plt.show()
```


    
![png](purchase_amount_outlier_boxplot.png)
    



```python
df["purchase_amount"].quantile([0.25, 0.50, 0.75])
```




    0.25    39.0
    0.50    60.0
    0.75    81.0
    Name: purchase_amount, dtype: float64




```python
plt.boxplot(df['review_rating'].dropna())
plt.title('review rating Outliers')
plt.ylabel('review rating')
plt.show()
```


    
![png](review_rating_outlier_boxplot.png)
    



```python
df["review_rating"].quantile([0.25, 0.50, 0.75])
```




    0.25    3.1
    0.50    3.8
    0.75    4.4
    Name: review_rating, dtype: float64




```python
!pip install pymysql sqlalchemy
```

    Collecting pymysql
      Downloading pymysql-1.2.4-py3-none-any.whl.metadata (4.2 kB)
    Requirement already satisfied: sqlalchemy in c:\users\hp\anaconda3\lib\site-packages (2.0.39)
    Requirement already satisfied: greenlet!=0.4.17 in c:\users\hp\anaconda3\lib\site-packages (from sqlalchemy) (3.1.1)
    Requirement already satisfied: typing-extensions>=4.6.0 in c:\users\hp\anaconda3\lib\site-packages (from sqlalchemy) (4.16.0)
    Downloading pymysql-1.2.4-py3-none-any.whl (46 kB)
    Installing collected packages: pymysql
    Successfully installed pymysql-1.2.4
    


```python
import pandas as pd
from sqlalchemy import create_engine
```


```python
from sqlalchemy import create_engine

import os
from sqlalchemy import create_engine

# Set these variables in your local environment; do not commit credentials.
username = os.getenv("MYSQL_USER", "root")
password = os.environ["MYSQL_PASSWORD"]
host = os.getenv("MYSQL_HOST", "localhost")
port = os.getenv("MYSQL_PORT", "3306")
database = os.getenv("MYSQL_DATABASE", "customer_behavior")

engine = create_engine(
    f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"
)
```


```python
# step 2: load dataframe into mysql
table_name = "customer"  
df.to_sql(table_name, engine, if_exists = "replace", index=False)

# read back sample
pd.read_sql("SELECT * FROM customer",engine)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>customer_id</th>
      <th>age</th>
      <th>gender</th>
      <th>item_purchased</th>
      <th>category</th>
      <th>purchase_amount</th>
      <th>location</th>
      <th>size</th>
      <th>color</th>
      <th>season</th>
      <th>review_rating</th>
      <th>subscription_status</th>
      <th>shipping_type</th>
      <th>discount_applied</th>
      <th>promo_code_used</th>
      <th>previous_purchases</th>
      <th>payment_method</th>
      <th>frequency_of_purchases</th>
      <th>age_group</th>
      <th>purchase_frequency_days</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>55</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>53</td>
      <td>Kentucky</td>
      <td>L</td>
      <td>Gray</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>14</td>
      <td>Venmo</td>
      <td>Fortnightly</td>
      <td>Middle_Age</td>
      <td>14</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>19</td>
      <td>Male</td>
      <td>Sweater</td>
      <td>Clothing</td>
      <td>64</td>
      <td>Maine</td>
      <td>L</td>
      <td>Maroon</td>
      <td>Winter</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Express</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>2</td>
      <td>Cash</td>
      <td>Fortnightly</td>
      <td>young_Adult</td>
      <td>14</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>50</td>
      <td>Male</td>
      <td>Jeans</td>
      <td>Clothing</td>
      <td>73</td>
      <td>Massachusetts</td>
      <td>S</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>23</td>
      <td>Credit Card</td>
      <td>Weekly</td>
      <td>Middle_Age</td>
      <td>7</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>21</td>
      <td>Male</td>
      <td>Sandals</td>
      <td>Footwear</td>
      <td>90</td>
      <td>Rhode Island</td>
      <td>M</td>
      <td>Maroon</td>
      <td>Spring</td>
      <td>3.5</td>
      <td>Yes</td>
      <td>Next Day Air</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>49</td>
      <td>PayPal</td>
      <td>Weekly</td>
      <td>young_Adult</td>
      <td>7</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>45</td>
      <td>Male</td>
      <td>Blouse</td>
      <td>Clothing</td>
      <td>49</td>
      <td>Oregon</td>
      <td>M</td>
      <td>Turquoise</td>
      <td>Spring</td>
      <td>2.7</td>
      <td>Yes</td>
      <td>Free Shipping</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>31</td>
      <td>PayPal</td>
      <td>Annually</td>
      <td>Middle_Age</td>
      <td>365</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>3895</th>
      <td>3896</td>
      <td>40</td>
      <td>Female</td>
      <td>Hoodie</td>
      <td>Clothing</td>
      <td>28</td>
      <td>Virginia</td>
      <td>L</td>
      <td>Turquoise</td>
      <td>Summer</td>
      <td>4.2</td>
      <td>No</td>
      <td>2-Day Shipping</td>
      <td>No</td>
      <td>No</td>
      <td>32</td>
      <td>Venmo</td>
      <td>Weekly</td>
      <td>Adult</td>
      <td>7</td>
    </tr>
    <tr>
      <th>3896</th>
      <td>3897</td>
      <td>52</td>
      <td>Female</td>
      <td>Backpack</td>
      <td>Accessories</td>
      <td>49</td>
      <td>Iowa</td>
      <td>L</td>
      <td>White</td>
      <td>Spring</td>
      <td>4.5</td>
      <td>No</td>
      <td>Store Pickup</td>
      <td>No</td>
      <td>No</td>
      <td>41</td>
      <td>Bank Transfer</td>
      <td>Bi-Weekly</td>
      <td>Middle_Age</td>
      <td>14</td>
    </tr>
    <tr>
      <th>3897</th>
      <td>3898</td>
      <td>46</td>
      <td>Female</td>
      <td>Belt</td>
      <td>Accessories</td>
      <td>33</td>
      <td>New Jersey</td>
      <td>L</td>
      <td>Green</td>
      <td>Spring</td>
      <td>2.9</td>
      <td>No</td>
      <td>Standard</td>
      <td>No</td>
      <td>No</td>
      <td>24</td>
      <td>Venmo</td>
      <td>Quarterly</td>
      <td>Middle_Age</td>
      <td>90</td>
    </tr>
    <tr>
      <th>3898</th>
      <td>3899</td>
      <td>44</td>
      <td>Female</td>
      <td>Shoes</td>
      <td>Footwear</td>
      <td>77</td>
      <td>Minnesota</td>
      <td>S</td>
      <td>Brown</td>
      <td>Summer</td>
      <td>3.8</td>
      <td>No</td>
      <td>Express</td>
      <td>No</td>
      <td>No</td>
      <td>24</td>
      <td>Venmo</td>
      <td>Weekly</td>
      <td>Adult</td>
      <td>7</td>
    </tr>
    <tr>
      <th>3899</th>
      <td>3900</td>
      <td>52</td>
      <td>Female</td>
      <td>Handbag</td>
      <td>Accessories</td>
      <td>81</td>
      <td>California</td>
      <td>M</td>
      <td>Beige</td>
      <td>Spring</td>
      <td>3.1</td>
      <td>No</td>
      <td>Store Pickup</td>
      <td>No</td>
      <td>No</td>
      <td>33</td>
      <td>Venmo</td>
      <td>Quarterly</td>
      <td>Middle_Age</td>
      <td>90</td>
    </tr>
  </tbody>
</table>
<p>3900 rows × 20 columns</p>
</div>




```python

```
