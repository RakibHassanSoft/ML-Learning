# Machine Learning Data Preparation Handbook
## Raw Data থেকে Model-Ready Data — বাংলা গাইড

এই README-টি Machine Learning-এর dataset প্রস্তুত করার জন্য একটি ব্যবহারিক reference। এখানে EDA, Data Cleaning, Missing Values, Outlier, Feature Engineering, Encoding, Scaling, Feature Selection, Train/Test Split, Data Leakage, Pipeline এবং Model Evaluation ধাপে ধাপে ব্যাখ্যা করা হয়েছে।

**এই সংস্করণে অতিরিক্ত:** প্রতিটি গুরুত্বপূর্ণ technique-এর নিচে **কখন ব্যবহার করবেন** নির্দেশনা যোগ করা হয়েছে, যাতে dataset-এর পরিস্থিতি দেখে technique বেছে নিতে পারেন।

**গুরুত্বপূর্ণ:** সব dataset-এ সব technique ব্যবহার করতে হয় না। কোন technique ব্যবহার করবেন তা নির্ভর করবে dataset, prediction problem, model এবং বাস্তব business context-এর ওপর।

---

# কীভাবে এই গাইড ব্যবহার করবেন

প্রতিটি topic পড়ার সময় এই ৫টি প্রশ্নের উত্তর খুঁজবেন:

1. Technique বা function-টি কী কাজ করে?
2. কেন এটি দরকার?
3. কোন পরিস্থিতিতে ব্যবহার করব?
4. এর mathematical idea বা formula কী?
5. ছোট dummy example-এ হিসাব করলে কী দাঁড়ায়?

এই গাইডের formula-গুলো plain text-এ লেখা হয়েছে, যাতে Markdown preview-তে LaTeX/math rendering-এর ওপর নির্ভর করতে না হয়।

---

# 0. Dummy Dataset এবং Basic Setup

ধরা যাক, একটি subscription company জানতে চায় কোন customer subscription renew করবে।

প্রতিটি row একজন customer-কে বোঝায়।

- `customer_id`: Customer-এর identifier
- `age`: Customer-এর বয়স
- `monthly_spend`: মাসিক খরচ
- `months_active`: কত মাস ধরে customer active
- `support_tickets`: Support ticket সংখ্যা
- `plan`: Basic, Standard অথবা Premium
- `city`: Customer-এর city group
- `used_mobile_app`: Yes/No
- `renewed`: Target column; 1 মানে renew করেছে, 0 মানে করেনি

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = {
    "customer_id": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    "age": [22, 35, 47, 29, 61, 42, 31, 55, 26, 39],
    "monthly_spend": [20, 50, 90, 30, 100, 60, 40, 80, 25, 55],
    "months_active": [2, 14, 30, 5, 48, 20, 8, 42, 3, 18],
    "support_tickets": [4, 1, 0, 3, 1, 2, 5, 0, 4, 1],
    "plan": ["Basic", "Premium", "Premium", "Standard", "Premium",
             "Standard", "Basic", "Premium", "Basic", "Standard"],
    "city": ["North", "South", "East", "West", "North",
             "East", "South", "West", "North", "East"],
    "used_mobile_app": ["Yes", "No", "Yes", "Yes", "Yes",
                        "No", "No", "Yes", "Yes", "No"],
    "renewed": [0, 1, 1, 0, 1, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Practice-এর জন্য কিছু data-quality issue যোগ করি
df.loc[3, "monthly_spend"] = np.nan
df.loc[8, "age"] = np.nan
df.loc[1, "plan"] = " premium "
df.loc[5, "city"] = "EAST "
df.loc[6, "support_tickets"] = -2

# ইচ্ছাকৃতভাবে একটি duplicate row যোগ করি
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

df.head()
```

---

# PART 1 — Exploratory Data Analysis (EDA)

EDA হলো model train করার আগে dataset-কে বোঝার প্রক্রিয়া। এর মাধ্যমে data type, distribution, missing value, unusual value এবং feature-এর relationship সম্পর্কে ধারণা পাওয়া যায়।

## 1.1 Dataset preview

**কখন ব্যবহার করবেন:** ডেটাসেট নতুন হলে, অথবা কোনো cleaning/modeling করার আগে কয়েকটি row দেখে column-এর মান, formatting, ভুল entry ও অপ্রত্যাশিত pattern বুঝতে এটি ব্যবহার করুন। শুধু `head()` দেখে পুরো dataset সম্পর্কে সিদ্ধান্ত নেবেন না; `sample()`-ও দেখুন।


```python
df.head()       # প্রথম ৫টি row
df.tail()       # শেষ ৫টি row
df.sample(5, random_state=42)  # random ৫টি row
```

**কেন ব্যবহার করব:** Dataset-এর শুরু, শেষ এবং random অংশ দেখে data কেমন তা বোঝার জন্য।

## 1.2 Dataset size

**কখন ব্যবহার করবেন:** কতটি row ও column আছে, dataset খুব ছোট কি না, feature-এর সংখ্যা কত, অথবা কোনো operation-এর আগে-পরে row/column কমেছে কি না যাচাই করতে ব্যবহার করুন।


```python
df.shape
len(df)
df.columns.tolist()
```

- `shape` ফলাফল দেয় `(rows, columns)`।
- `len(df)` মোট row সংখ্যা দেয়।
- `columns` column name দেখায়।

## 1.3 Data type ও non-null count

**কখন ব্যবহার করবেন:** প্রতিটি column-এর data type, non-null count এবং memory usage যাচাই করতে ব্যবহার করুন—বিশেষ করে CSV/Excel থেকে data load করার পর। সংখ্যা string হিসেবে, date object হিসেবে, বা category ভুল type-এ এলে modeling-এর আগে ঠিক করুন।


```python
df.info()
df.dtypes
```

কোনো number যদি string হিসেবে থাকে, তাহলে numerical calculation সঠিকভাবে নাও হতে পারে। তাই modeling-এর আগে data type যাচাই করতে হবে।

## 1.4 Summary statistics

**কখন ব্যবহার করবেন:** Numerical column-এর range, central tendency, spread এবং অস্বাভাবিক min/max দ্রুত দেখতে ব্যবহার করুন। Categorical column-এর জন্য `describe(include='all')` বা `value_counts()` দেখুন। Summary statistics একা data quality বা distribution পুরোপুরি প্রমাণ করে না; plot-ও দেখুন।


```python
df.describe()
df.describe(include="all")
df.describe(include=["object"])
```

Numerical summary-তে সাধারণত count, mean, standard deviation, minimum, quartile এবং maximum দেখা যায়।

### Mean — গড়

**কখন ব্যবহার করবেন:** যখন distribution মোটামুটি symmetric, extreme outlier নেই, এবং গড় মানটি আপনার প্রশ্নের জন্য অর্থবহ—যেমন সাধারণ পরীক্ষার নম্বর বা সমজাতীয় measurement—তখন ব্যবহার করুন। Skewed data বা বড় outlier থাকলে median বেশি উপযোগী হতে পারে।


**আসলে Mean কী? (মনে মনে কল্পনা করুন)**

Mean হলো সব value-কে এক জায়গায় জড়ো করে সমানভাবে ভাগ করলে প্রত্যেকে যে পরিমাণ পেত, সেই পরিমাণ। যেমন 3 জনের কাছে যথাক্রমে 10, 20, 30 টাকা আছে। সব টাকা একত্রে 60 টাকা; 3 জনে সমান ভাগ করলে প্রত্যেকে 20 টাকা পাবে। তাই Mean = 20।

এটিকে একটি **balance point** বা ভারসাম্যের বিন্দুও ভাবতে পারেন: সংখ্যাগুলোর ভারসাম্য যেখানে দাঁড়ায়। কোনো একটি value খুব বড় হলে সেটি এই balance point-কে নিজের দিকে টেনে নেয়।


**Formula (plain text):**

`Mean = সব observation-এর যোগফল / observation-এর সংখ্যা`

অর্থাৎ,

`Mean = (x1 + x2 + ... + xn) / n`

এখানে:
- `x1, x2, ... xn` = প্রতিটি data value
- `n` = মোট observation সংখ্যা

**উদাহরণ:** বয়স `[20, 30, 40]`

`Mean = (20 + 30 + 40) / 3 = 30`

**কখন ব্যবহার:** Data মোটামুটি symmetric হলে এবং extreme value খুব বেশি প্রভাব না ফেললে।

**সতর্কতা:** Outlier থাকলে mean অনেকটা বদলে যেতে পারে।

### Median — মাঝের মান

**কখন ব্যবহার করবেন:** যখন data skewed, income/price-এর মতো extreme value আছে, অথবা typical middle observation বোঝা দরকার—তখন ব্যবহার করুন। Ordinal data-তেও median উপযোগী হতে পারে।


**আসলে Median কী? (মনে মনে কল্পনা করুন)**

সব value-কে ছোট থেকে বড় করে এক লাইনে দাঁড় করান। ঠিক মাঝখানে যে value থাকে সেটিই Median। এটি মোট যোগফল ভাগ করে বের করা হয় না; এটি অবস্থান বা position-এর ওপর নির্ভর করে। তাই একটি অস্বাভাবিক বড় value লাইনের একেবারে শেষে থাকলে মাঝের অবস্থান সাধারণত বদলায় না।


Data ছোট থেকে বড় সাজানোর পর মাঝের value হলো median।

উদাহরণ:
- `[10, 20, 30]` হলে median = 20
- `[10, 20, 30, 40]` হলে median = `(20 + 30) / 2 = 25`

**কেন দরকার:** Skewed data বা outlier থাকলে median সাধারণত mean-এর চেয়ে robust হয়।

### Variance — ছড়িয়ে থাকার পরিমাপ

**কখন ব্যবহার করবেন:** দুটি group বা feature-এর variability তুলনা করতে, অথবা কোনো feature কতটা ছড়ানো তা পরিমাপ করতে ব্যবহার করুন। Variance-এর unit squared হয়; সহজে ব্যাখ্যা করতে চাইলে Standard Deviation দেখুন।


**Deviation (বিচ্যুতি) কী?** কোনো value গড় থেকে কতটা দূরে, এবং কোন দিকে—সেটি হলো deviation: `x - mean`। যেমন mean 10, value 7 হলে deviation -3; value 13 হলে deviation +3।

**Squared deviation কী?** Deviation-কে square করা: `(x - mean)^2`। এতে negative sign চলে যায় এবং বড় দূরত্বের প্রভাব বাড়ে।

**Variance কী?** সব squared deviation-এর গড় (sample estimate-এ denominator `n-1`)। অর্থাৎ data mean থেকে গড়ে কতটা squared distance-এ ছড়িয়েছে তার পরিমাপ।


**আসলে Variance কী? (মনে মনে কল্পনা করুন)**

Variance বলে data-গুলো Mean-এর আশেপাশে কতটা ছড়িয়ে আছে। দুটি ক্লাসের গড় নম্বরই 50 হতে পারে, কিন্তু এক ক্লাসের নম্বর যদি 48, 50, 52 হয় এবং অন্য ক্লাসের নম্বর 10, 50, 90 হয়, তাহলে দ্বিতীয় ক্লাসের নম্বর অনেক বেশি ছড়ানো। তাই তার Variance বেশি।

Variance সরাসরি মূল unit-এ থাকে না, কারণ deviation-কে square করা হয়। যেমন বয়সের ক্ষেত্রে variance-এর unit হবে বছর²। এই কারণেই Variance-এর square root নিয়ে Standard Deviation পাওয়া যায়, যা আবার মূল unit-এ ফিরে আসে।

**Squared deviation কী?**

প্রথমে প্রতিটি value থেকে Mean বাদ দিয়ে deviation বের করা হয়: `deviation = value - mean`। এরপর সেই deviation-কে নিজের সঙ্গে গুণ করা হয়: `squared deviation = (value - mean) * (value - mean)`।

উদাহরণ: Mean = 4 হলে value 2-এর deviation = 2 - 4 = -2; squared deviation = (-2) * (-2) = 4। Value 6-এর deviation = 2; squared deviation = 2 * 2 = 4।

**কেন square করি?** (1) Mean-এর নিচের negative deviation এবং উপরের positive deviation যেন যোগ হয়ে শূন্য না হয়ে যায়; (2) বড় deviation-কে বেশি গুরুত্ব দিতে। যেমন deviation 2 হলে square 4, কিন্তু deviation 4 হলে square 16—দূরত্ব দ্বিগুণ হলে squared contribution চার গুণ হয়।


Population variance:

`Variance = Σ(xi - mean)^2 / N`

Sample variance:

`Sample variance = Σ(xi - sample_mean)^2 / (n - 1)`

এখানে `n - 1`-কে degrees of freedom বলা হয়। Sample থেকে population variance estimate করার সময় sample mean-ও একই data থেকে estimate করা হয়েছে; তাই `n` নয়, `n-1` দিয়ে ভাগ করলে variance-এর unbiased estimate পাওয়া যায়।

এখানে:
- `xi` = একটি observation বা dataset-এর একটি নির্দিষ্ট value
- `mean` বা `sample_mean` = গড়
- `N` = population-এর observation সংখ্যা
- `n` = sample-এর observation সংখ্যা
- `Σ` = সব term যোগ করতে হবে; যেমন 4টি row থাকলে চারটি squared deviation-ই যোগ হবে
- `(xi - mean)^2` = গড় থেকে দূরত্বের square

উদাহরণ: `[2, 4, 6]`, mean = 4

Squared deviations:
- `(2 - 4)^2 = 4`
- `(4 - 4)^2 = 0`
- `(6 - 4)^2 = 4`

Population variance = `(4 + 0 + 4) / 3 = 2.667`

**কেন square করা হয়:** Positive ও negative deviation যেন একে অন্যকে cancel না করে এবং বড় deviation বেশি penalty পায়।

### Standard Deviation (SD)

**কখন ব্যবহার করবেন:** Data mean-এর আশেপাশে কতটা ছড়িয়েছে বোঝাতে, Z-score হিসাব করতে, অথবা StandardScaler-এর ধারণা বুঝতে ব্যবহার করুন। Distribution খুব skewed বা heavy-tailed হলে SD-এর পাশাপাশি median ও IQR-ও দেখুন।


**আসলে Standard Deviation কী? (মনে মনে কল্পনা করুন)**

Standard Deviation বা SD হলো Mean থেকে data সাধারণত কতটা দূরে ছড়ায় তার একটি মাপ। Variance-এর square root নেওয়ার ফলে এটি মূল feature-এর unit-এ ফিরে আসে। যেমন বয়সের SD 5 হলে সেটি 5 বছর হিসেবে বোঝা যায়; বয়সের variance 25 হলে সেটি 25 বছর², যা intuitively বোঝা কঠিন।

SD ছোট হলে value-গুলো Mean-এর কাছাকাছি গুচ্ছাকারে থাকে। SD বড় হলে value-গুলো বেশি দূরে ছড়ায়। তবে SD প্রতিটি value-এর সঠিক দূরত্ব নয়; এটি পুরো distribution-এর spread-এর একটি summary।


`Standard deviation = sqrt(Variance)`

Variance-এর square root নেওয়া হয়, যাতে spread আবার মূল feature-এর unit-এ প্রকাশ পায়।

উপরের উদাহরণে:

`SD = sqrt(2.667) ≈ 1.633`

**কখন ব্যবহার:** Data কতটা ছড়ানো, Z-score বা StandardScaler বুঝতে।

## 1.5 Unique value ও category count

**কখন ব্যবহার করবেন:** Categorical column-এ কী কী label আছে, spelling/capitalization-এর পার্থক্য, rare category, অথবা unexpected category খুঁজতে ব্যবহার করুন। Encoding করার আগে এটি বিশেষভাবে দরকারি।


```python
df.nunique()
df["plan"].unique()
df["plan"].value_counts()
```

Encoding-এর আগে category spelling, capitalization এবং অপ্রত্যাশিত label খুঁজতে এটি কাজে লাগে।

## 1.6 Missing value check

**কখন ব্যবহার করবেন:** Imputation বা row/column বাদ দেওয়ার আগে কোন column-এ কত missing আছে এবং কোন row-তে missing আছে তা শনাক্ত করতে ব্যবহার করুন। Missing percentage দেখে একা সিদ্ধান্ত নেবেন না—missing কেন হয়েছে এবং target-এর সঙ্গে সম্পর্ক আছে কি না বিবেচনা করুন।


**Missing value কী?**

কোনো row-তে কোনো feature-এর মান রেকর্ড না থাকলে সেটি missing value। যেমন একজন customer-এর বয়স জানা আছে, কিন্তু monthly spend লেখা নেই। Pandas সাধারণত এ ধরনের numeric missing value-কে `NaN` হিসেবে দেখায়।

**Missing percentage কী বোঝায়?** একটি column-এর মোট row-এর মধ্যে কত অংশে value নেই। 100 জনের মধ্যে 12 জনের বয়স না থাকলে missing percentage 12%। এটি দেখে বোঝা যায় সমস্যাটি ছোট নাকি বড়; কিন্তু শুধু percentage দেখে missing value বাদ দেওয়া বা পূরণ করার সিদ্ধান্ত নেওয়া যায় না।


```python
df.isna().sum()

missing_percent = (df.isna().mean() * 100).sort_values(ascending=False)
missing_percent

df[df.isna().any(axis=1)]
```

### Missing percentage-এর হিসাব

`Missing percentage = (missing value count / total row count) * 100`

উদাহরণ: 100 row-এর মধ্যে 12টি value missing:

`(12 / 100) * 100 = 12%`

এটি প্রতিটি column-এ কত শতাংশ value অনুপস্থিত তা বুঝতে সাহায্য করে।

## 1.7 Distribution plot

**কখন ব্যবহার করবেন:** Numerical feature-এর skewness, multiple peaks, unusual range, outlier এবং distribution-এর আকৃতি বুঝতে histogram/KDE ব্যবহার করুন। Bin সংখ্যা বদলালে plot বদলাতে পারে, তাই একটিমাত্র plot-কে চূড়ান্ত প্রমাণ ভাববেন না।


```python
sns.histplot(data=df, x="monthly_spend", bins=10, kde=True)
plt.show()

sns.boxplot(data=df, x="monthly_spend")
plt.show()
```

- Histogram: numerical value কীভাবে ছড়িয়েছে তা দেখায়।
- Boxplot: median, quartile এবং সম্ভাব্য outlier দেখায়।
- KDE: distribution-এর smooth density curve দেখায়।

## 1.8 Category distribution

**কখন ব্যবহার করবেন:** কোন category কতবার এসেছে, class/category imbalance আছে কি না, এবং rare বা ভুল label আছে কি না দেখতে ব্যবহার করুন।


```python
df["plan"].value_counts()

sns.countplot(data=df, x="plan")
plt.xticks(rotation=30)
plt.show()
```

Rare category, category imbalance এবং ভুল label শনাক্ত করতে সাহায্য করে।

## 1.9 Feature বনাম target

**কখন ব্যবহার করবেন:** কোন feature-এর মান target class বা target value অনুযায়ী বদলায় কি না প্রাথমিকভাবে বুঝতে ব্যবহার করুন। এটি exploratory analysis; শুধু plot দেখে causation বা feature-এর নিশ্চিত predictive value দাবি করবেন না।


```python
df.groupby("plan")["renewed"].mean()

df.groupby("used_mobile_app")["renewed"].mean()

sns.boxplot(data=df, x="renewed", y="monthly_spend")
plt.show()
```

যেহেতু `renewed` হলো 0/1, তাই group-এর mean আসলে renewal rate।

উদাহরণ: কোনো group-এ target `[1, 1, 0, 1]` হলে:

`Renewal rate = (1 + 1 + 0 + 1) / 4 = 0.75 = 75%`

এটি association দেখায়, causation প্রমাণ করে না।

## 1.10 Correlation

**কখন ব্যবহার করবেন:** দুটি numerical feature একসঙ্গে বাড়ে/কমে কি না, অথবা feature redundancy/multicollinearity-এর সম্ভাবনা আছে কি না দেখতে ব্যবহার করুন। Correlation causation নয়; nonlinear relationship থাকলে Pearson correlation কমও হতে পারে।


Correlation দুইটি numerical variable-এর সম্পর্কের দিক ও শক্তি মাপে।

```python
numeric_df = df.select_dtypes(include="number")
corr_matrix = numeric_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()
```

### Pearson correlation formula

**কখন ব্যবহার করবেন:** দুটি numerical variable-এর মধ্যে linear relationship মাপতে ব্যবহার করুন। Relationship monotonic কিন্তু nonlinear হতে পারে, অথবা outlier থাকতে পারে—এমন ক্ষেত্রে Spearman-ও পরীক্ষা করুন।


`r = Σ[(xi - mean_x) * (yi - mean_y)] / sqrt(Σ(xi - mean_x)^2 * Σ(yi - mean_y)^2)`

এখানে:
- `xi` = X-এর প্রতিটি value
- `yi` = Y-এর প্রতিটি value
- `mean_x` = X-এর গড়
- `mean_y` = Y-এর গড়
- `Σ` = সব observation-এর term যোগ
- `r` = correlation coefficient

`r`-এর মান -1 থেকে +1-এর মধ্যে থাকে।

- `+1`: Perfect positive linear relationship
- `-1`: Perfect negative linear relationship
- `0`: Linear relationship নেই বা খুব দুর্বল

উদাহরণ: X বাড়লে Y-ও নিয়মিত বাড়ে, তাহলে positive correlation হতে পারে।

**সতর্কতা:** Correlation মানেই causation নয়। Pearson মূলত linear relationship মাপে; nonlinear সম্পর্ক থাকলেও Pearson কম হতে পারে।

---

# PART 2 — Data Cleaning

Data cleaning হলো ভুল, inconsistent, duplicate অথবা invalid value শনাক্ত করে সঠিকভাবে handle করা।

## 2.1 Duplicate row

**কখন ব্যবহার করবেন:** একই record ভুল করে একাধিকবার এসেছে কি না যাচাই করতে ব্যবহার করুন। Duplicate সত্যিকারের repeated transaction/event হলে business meaning যাচাই না করে মুছবেন না; unique key বা subset column দিয়ে duplicate নির্ধারণ করুন।


```python
df.duplicated().sum()
df = df.drop_duplicates()
df.duplicated().sum()
```

সব column একই হলে exact duplicate ধরা হয়। তবে একই customer-এর একাধিক valid transaction duplicate নয়। প্রয়োজনে নির্দিষ্ট key column দিয়ে duplicate নির্ধারণ করুন।

## 2.2 Text category clean করা

**কখন ব্যবহার করবেন:** Category-র spelling, leading/trailing space, capitalization বা একই অর্থের ভিন্ন label একীভূত করতে ব্যবহার করুন। Free-text description-এ নির্বিচারে lowercase/replace করবেন না, কারণ অর্থ বা নাম নষ্ট হতে পারে।


```python
df["plan"] = df["plan"].str.strip().str.title()
df["city"] = df["city"].str.strip().str.title()

df["plan"].value_counts()
df["city"].value_counts()
```

- `str.strip()` শুরু ও শেষের whitespace সরায়।
- `str.lower()` ছোট হাতের অক্ষর করে।
- `str.upper()` বড় হাতের অক্ষর করে।
- `str.title()` প্রতিটি শব্দের প্রথম অক্ষর capital করে।

ভিন্ন অর্থের category যেন ভুল করে এক category-তে না মেশে, সেটি যাচাই করতে হবে।

## 2.3 Data type conversion

**কখন ব্যবহার করবেন:** Column-এর semantic meaning অনুযায়ী type ঠিক করতে ব্যবহার করুন—যেমন date-কে datetime, numeric string-কে number, এবং category-কে category type করা। Conversion-এর সময় invalid value তৈরি হচ্ছে কি না যাচাই করুন।


```python
df["age"] = pd.to_numeric(df["age"], errors="coerce")
# df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")
df.dtypes
```

`errors="coerce"` invalid value-কে NaN করে। তাই conversion-এর পরে missing value আবার পরীক্ষা করতে হবে।

## 2.4 Invalid value

**কখন ব্যবহার করবেন:** Domain rule অনুযায়ী অসম্ভব বা অবৈধ value শনাক্ত করতে ব্যবহার করুন—যেমন negative age বা 100%-এর বেশি percentage। আগে domain rule নিশ্চিত করুন; অস্বাভাবিক মান সবসময় ভুল নয়।


```python
invalid_age = df[df["age"] <= 0]
invalid_spend = df[df["monthly_spend"] < 0]
invalid_tickets = df[df["support_tickets"] < 0]
```

Domain rule দিয়ে valid range নির্ধারণ করুন। যেমন বয়স 0-এর কম হতে পারে না, কিন্তু 90 বছর বয়স অস্বাভাবিক হলেও অসম্ভব নয়।

## 2.5 Invalid value-কে missing করা

**কখন ব্যবহার করবেন:** কোনো value যে ভুল/অবিশ্বাসযোগ্য তা নিশ্চিত, কিন্তু সঠিক মান জানা নেই—এমন হলে সেটিকে missing হিসেবে চিহ্নিত করুন, যাতে পরে উপযুক্ত imputation বা exclusion করা যায়।


```python
df.loc[df["support_tickets"] < 0, "support_tickets"] = np.nan
```

শুধু নিশ্চিত invalid value-কে missing করুন। সন্দেহজনক মান মানেই ভুল নয়।

---

# PART 3 — Missing Value Handling

Missing value handle করার পদ্ধতি বেছে নেওয়ার আগে কেন value missing তা বোঝার চেষ্টা করুন।

## 3.1 Row বা column বাদ দেওয়া

**কখন ব্যবহার করবেন:** Row বাদ দিন যখন missing record খুব অল্প, বাদ দিলে selection bias হবে না, এবং পর্যাপ্ত data থাকবে। Column বাদ দেওয়ার কথা ভাবুন যখন missing অত্যন্ত বেশি এবং feature-টি প্রয়োজনীয় তথ্য দিচ্ছে না। Target column missing হলে সাধারণত supervised training row বাদ দিতে হয়; সিদ্ধান্তের কারণ লিখে রাখুন।


**Missing row/column drop করার মানে কী?**

Row drop মানে যে observation-এ প্রয়োজনীয় value নেই, সেই সম্পূর্ণ record dataset থেকে বাদ দেওয়া। Column drop মানে একটি feature-ই বাদ দেওয়া। কল্পনা করুন একটি survey sheet: একটি ব্যক্তির form অসম্পূর্ণ হলে row বাদ যায়; কোনো প্রশ্নের উত্তর প্রায় কারও কাছেই না থাকলে পুরো question-column বাদ দেওয়ার কথা ভাবা যায়।


```python
df = df.dropna(subset=["renewed"])

# সব missing row বাদ দেওয়ার উদাহরণ:
# df = df.dropna()

# কোনো column বাদ দেওয়ার উদাহরণ:
# df = df.drop(columns=["mostly_empty_column"])
```

**কখন:** খুব অল্প row missing এবং বাদ দিলে bias তৈরি হওয়ার ঝুঁকি কম হলে। Target missing থাকলে supervised learning-এর ক্ষেত্রে সাধারণত সেই row train করা যায় না।

**সতর্কতা:** অনেক row বাদ দিলে sample ছোট হয় এবং systematic missingness থাকলে bias হতে পারে।

## 3.2 Mean imputation

**কখন ব্যবহার করবেন:** Numerical feature-এর missing value পূরণে ব্যবহার করতে পারেন যখন distribution মোটামুটি symmetric, outlier কম, এবং সহজ baseline দরকার। এটি variance কমিয়ে দিতে পারে; skewed data বা outlier থাকলে median বিবেচনা করুন।


**Mean imputation কী?**

যে numerical cell ফাঁকা, সেখানে ঐ column-এর observed value-গুলোর গড় বসানো হয়। কল্পনা করুন ক্লাসের একজনের নম্বর লেখা নেই; বাকি শিক্ষার্থীদের গড় নম্বর দিয়ে ফাঁকা জায়গাটি পূরণ করা হলো। এটি dataset-কে complete করে, কিন্তু আসল ব্যক্তির নম্বর জানা যায় না—শুধু একটি অনুমান বসে।


`Mean = value sum / number of observed values`

উদাহরণ: `[10, 20, NaN, 30]`

Observed value-এর mean:

`Mean = (10 + 20 + 30) / 3 = 20`

Missing value 20 দিয়ে পূরণ করা যায়।

```python
df["age"] = df["age"].fillna(df["age"].mean())
```

**কখন:** Numerical data মোটামুটি symmetric এবং outlier কম হলে।

**সীমাবদ্ধতা:** Variance কমিয়ে দিতে পারে; outlier দ্বারা প্রভাবিত হয়।

## 3.3 Median imputation

**কখন ব্যবহার করবেন:** Numerical feature skewed হলে, outlier থাকলে, বা typical middle value দিয়ে missing পূরণ করতে চাইলে ব্যবহার করুন। Median imputation-ও uncertainty কম দেখাতে পারে; প্রয়োজনে missing indicator যোগ করুন।


**Median imputation কী?**

ফাঁকা numerical cell-এ observed value-গুলোর মাঝের value বসানো হয়। এটি এমন, যেন লাইনে দাঁড়ানো value-গুলোর মাঝখানের জনকে representative value হিসেবে নেওয়া। খুব বড় বা ছোট অস্বাভাবিক value থাকলেও median তুলনামূলকভাবে স্থির থাকে।


উদাহরণ: `[10, 20, NaN, 30, 100]`

Observed sorted values `[10, 20, 30, 100]`

Median = `(20 + 30) / 2 = 25`

```python
df["monthly_spend"] = df["monthly_spend"].fillna(
    df["monthly_spend"].median()
)
```

**কখন:** Skewed data বা outlier থাকলে।

## 3.4 Mode imputation

**কখন ব্যবহার করবেন:** Categorical feature-এর missing value সবচেয়ে বেশি দেখা category দিয়ে পূরণ করতে ব্যবহার করুন, বিশেষত সহজ baseline হিসেবে। Missing হওয়াটাই অর্থবহ হলে `Unknown` category বা missing indicator বেশি উপযোগী হতে পারে।


**Mode imputation কী?**

Categorical column-এর সবচেয়ে বেশি দেখা label-টি missing জায়গায় বসানো হয়। যেমন plan column-এ Basic সবচেয়ে বেশি থাকলে ফাঁকা plan-এ Basic বসানো হতে পারে। এতে category distribution আরও বেশি Basic-এর দিকে ঝুঁকতে পারে—এই প্রভাব মাথায় রাখুন।


Mode হলো সবচেয়ে বেশি বার আসা value।

উদাহরণ: `["Basic", "Premium", "Basic", NaN]`

Mode = `"Basic"`

```python
df["plan"] = df["plan"].fillna(df["plan"].mode()[0])
```

**কখন:** Categorical column-এর missing value পূরণে। Missing হওয়াটাই গুরুত্বপূর্ণ হলে `"Unknown"` category-ও ব্যবহার করা যায়।

## 3.5 SimpleImputer

**কখন ব্যবহার করবেন:** Scikit-learn pipeline-এ training data থেকে mean/median/most-frequent/constant strategy শিখে একই নিয়ম validation/test/new data-তে প্রয়োগ করতে ব্যবহার করুন। Imputer অবশ্যই train split-এর ভেতরে fit করতে হবে, পুরো dataset-এ নয়—নইলে leakage হতে পারে।


```python
from sklearn.impute import SimpleImputer

numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="most_frequent")
```

`fit()` training data থেকে fill value শেখে। `transform()` সেই শেখা value ব্যবহার করে নতুন data পূরণ করে।

**অত্যন্ত গুরুত্বপূর্ণ:** Imputer training data-তে fit করতে হবে। Test data-তে নতুন করে median বা mode হিসাব করা যাবে না।

---

# PART 4 — Outlier Detection and Treatment

Outlier হলো distribution-এর তুলনায় অস্বাভাবিক বেশি বা কম value। এটি data-entry error, rare valid event অথবা গুরুত্বপূর্ণ signal হতে পারে।

## 4.1 IQR Method

**কখন ব্যবহার করবেন:** Skewed numerical data বা outlier-প্রবণ data-তে quartile-ভিত্তিক robust outlier flag তৈরি করতে ব্যবহার করুন। এটি সম্ভাব্য outlier চিহ্নিত করে; স্বয়ংক্রিয়ভাবে ভুল data প্রমাণ করে না।


**IQR কী এবং কী বোঝায়?**

IQR (Interquartile Range) হলো মাঝের 50% data যতটা জায়গা জুড়ে আছে তার দৈর্ঘ্য। Data সাজালে Q1 হলো 25% অবস্থানের মান এবং Q3 হলো 75% অবস্থানের মান। Q3 থেকে Q1 বাদ দিলে মাঝের অর্ধেক data-এর spread পাওয়া যায়।

**Quartile কল্পনা করুন:** 100টি value ছোট থেকে বড় সাজালে Q1 প্রায় 25তম অবস্থানের আশেপাশে, Median 50তম, Q3 75তম অবস্থানের আশেপাশে। তাই IQR extreme দুই প্রান্ত বাদ দিয়ে মাঝের অংশের spread বোঝায়।

**Boundary বা fence কী?** এটি outlier flag করার একটি নিয়মভিত্তিক সীমা। কোনো value boundary-এর বাইরে গেলেই সেটি ভুল—এমন নয়; শুধু আরও পরীক্ষা করার মতো unusual value।


প্রথমে data-কে ছোট থেকে বড় সাজান।

- Q1 = 25th percentile
- Q2 = 50th percentile বা median
- Q3 = 75th percentile
- IQR = Q3 - Q1

**Formula:**

`IQR = Q3 - Q1`

`Lower boundary = Q1 - 1.5 * IQR`

`Upper boundary = Q3 + 1.5 * IQR`

এখানে `1.5` একটি প্রচলিত rule-of-thumb multiplier, কোনো universal law নয়।

Dummy example:

Data: `[10, 12, 13, 14, 15, 18, 20, 100]`

ধরা যাক:
- Q1 = 12.75
- Q3 = 18.5
- IQR = 18.5 - 12.75 = 5.75
- Lower boundary = 12.75 - (1.5 * 5.75) = 4.125
- Upper boundary = 18.5 + (1.5 * 5.75) = 27.125

100 upper boundary-এর ওপরে, তাই এটি potential outlier।

```python
column = "monthly_spend"

Q1 = df[column].quantile(0.25)
Q3 = df[column].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df[column] < lower_bound) |
    (df[column] > upper_bound)
]
```

**কখন:** Skewed বা non-normal distribution-সহ numerical data-তে outlier flag করার একটি robust উপায় হিসেবে।

## 4.2 Z-score

**কখন ব্যবহার করবেন:** Distribution মোটামুটি normal/symmetric হলে mean থেকে কত standard deviation দূরে observation আছে তা মাপতে ব্যবহার করুন। Strongly skewed data বা extreme outlier থাকলে Z-score বিভ্রান্তিকর হতে পারে; IQR/robust method বিবেচনা করুন।


**Z-score আসলে কী?**

Z-score একটি value-কে Mean থেকে কত Standard Deviation দূরে আছে সেই scale-এ প্রকাশ করে। যেমন z = 2 মানে value-টি Mean-এর 2 SD ওপরে; z = -1.5 মানে Mean-এর 1.5 SD নিচে। এতে ভিন্ন unit-এর feature-কে standard deviation-এর একক দিয়ে তুলনা করা যায়।


Z-score জানায় কোনো value mean থেকে কত standard deviation দূরে।

**Formula:**

`z = (x - mean) / standard_deviation`

এখানে:
- `x` = যে observation পরীক্ষা করছি
- `mean` = column-এর mean
- `standard_deviation` = column-এর standard deviation
- `z` = standardised distance

উদাহরণ:
- x = 80
- mean = 50
- SD = 10

`z = (80 - 50) / 10 = 3`

অর্থাৎ value-টি mean-এর 3 standard deviation ওপরে।

```python
z_scores = (
    df["monthly_spend"] - df["monthly_spend"].mean()
) / df["monthly_spend"].std()

possible_outliers = df[z_scores.abs() > 3]
```

`abs()` absolute value নেয়; তাই +3 এবং -3 উভয় দিকের extreme value ধরা হয়।

**কখন:** Distribution মোটামুটি symmetric/normal হলে সহায়ক। Strong skew বা extreme outlier থাকলে mean ও SD নিজেই বিকৃত হতে পারে।

## 4.3 Clipping / Capping

**কখন ব্যবহার করবেন:** Extreme value ভুল নয়, কিন্তু model-এ অতিরিক্ত প্রভাব ফেলছে—এমন হলে নির্দিষ্ট lower/upper threshold-এ value cap করতে ব্যবহার করুন। Threshold শুধু training data থেকে নির্ধারণ করুন এবং domain-এর বাস্তব extreme signal হারাচ্ছেন কি না যাচাই করুন।


**Clipping কী?**

Clipping মানে নির্ধারিত সর্বোচ্চ ও সর্বনিম্ন সীমার বাইরে যাওয়া value-কে সীমার কাছেই আটকে দেওয়া। ধরুন গ্রহণযোগ্য upper cap 100; কোনো value 160 হলে সেটিকে 100 করা হয়। Row বাদ যায় না, কিন্তু extreme magnitude হারিয়ে যায়।


কোনো value boundary-এর বাইরে গেলে boundary-তে আটকে দেওয়া হয়।

```python
df["monthly_spend_capped"] = df["monthly_spend"].clip(
    lower=lower_bound,
    upper=upper_bound
)
```

**কখন:** Extreme value valid, কিন্তু model-এ অতিরিক্ত influence ফেলছে বলে যুক্তিসঙ্গত কারণ থাকলে।

## 4.4 Outlier row বাদ দেওয়া

**কখন ব্যবহার করবেন:** শুধু যখন record স্পষ্টতই data-entry/measurement error, duplicate, বা task-এর বাইরে—তখন বাদ দিন। বৈধ rare event হলে বাদ দেবেন না; fraud/anomaly detection-এ সেগুলোই সবচেয়ে গুরুত্বপূর্ণ হতে পারে।


```python
df_without_outliers = df[
    df["monthly_spend"].between(lower_bound, upper_bound)
].copy()
```

শুধু confirmed data error বা শক্ত domain reason থাকলে বাদ দিন। Valid rare event বাদ দিলে real-world performance খারাপ হতে পারে।

---

# PART 5 — Feature Engineering

Feature engineering হলো existing data থেকে model-এর জন্য নতুন useful feature তৈরি করা।

## 5.1 Date feature extraction

**কখন ব্যবহার করবেন:** Date থেকে year, month, weekday, season, hour বা elapsed time বের করুন যখন সময়ের সঙ্গে আচরণ বদলায়। Raw timestamp একা সব model-এর জন্য অর্থবহ নয়; cyclic feature হলে sine/cosine encoding বিবেচনা করুন।


```python
date_df = pd.DataFrame({
    "signup_date": pd.to_datetime([
        "2024-01-15", "2024-06-20", "2025-02-10"
    ])
})

date_df["year"] = date_df["signup_date"].dt.year
date_df["month"] = date_df["signup_date"].dt.month
date_df["day"] = date_df["signup_date"].dt.day
date_df["weekday"] = date_df["signup_date"].dt.dayofweek
```

**কেন:** Month, weekday, seasonality বা event timing target-এর সঙ্গে সম্পর্কিত হতে পারে।

**সতর্কতা:** Prediction-এর সময় যে date বা information জানা থাকবে না, সেটি feature হিসেবে ব্যবহার করা যাবে না।

## 5.2 Binning

**কখন ব্যবহার করবেন:** Continuous feature-কে meaningful range/group-এ ভাগ করতে ব্যবহার করুন—যেমন age group বা risk band—যখন nonlinear threshold বা সহজ interpretability দরকার। Binning তথ্যের সূক্ষ্মতা কমায়; অকারণে continuous feature bin করবেন না।


**Binning কী?**

Binning হলো continuous numerical value-কে কয়েকটি bucket বা দলে ভাগ করা। বয়স 18, 22, 35, 62 হলে এগুলোকে Young, Adult, Senior-এর মতো group-এ রাখা যায়। এতে pattern সহজে বোঝা যায়, কিন্তু একই bucket-এর ভেতরের সূক্ষ্ম পার্থক্য হারিয়ে যায়।


Binning numerical value-কে group/category-তে ভাগ করে।

```python
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 25, 40, 60, np.inf],
    labels=["Young", "Adult", "Middle_Aged", "Senior"],
    right=False
)
```

**কেন:** Domain-based threshold বা সহজ ব্যাখ্যার প্রয়োজন হলে।

**সীমাবদ্ধতা:** Original numerical detail হারায়। Original feature বনাম binned feature validation-এ compare করুন।

## 5.3 Binary feature

**কখন ব্যবহার করবেন:** দুটি অবস্থা বা yes/no condition-কে 0/1-এ প্রকাশ করতে ব্যবহার করুন, যেমন `used_mobile_app`। Label-এর mapping পরিষ্কার রাখুন; 1 কোন অবস্থা বোঝায় তা documentation-এ লিখুন।


```python
df["used_mobile_app_binary"] = (
    df["used_mobile_app"].str.strip().str.lower() == "yes"
).astype(int)
```

এখানে Yes = 1 এবং No = 0। `astype(int)` Boolean True/False-কে 1/0 করে।

## 5.4 Interaction feature

**কখন ব্যবহার করবেন:** দুটি feature-এর যৌথ প্রভাব আলাদা করে ধরতে ব্যবহার করুন—যেমন price × quantity বা age × usage। Domain knowledge বা validation improvement থাকলে রাখুন; অকারণে সব pair তৈরি করলে feature explosion ও overfitting হতে পারে।


**Interaction feature কী?**

কোনো feature-এর প্রভাব অন্য feature-এর মানের ওপর বদলে গেলে interaction থাকতে পারে। উদাহরণ: Mobile app ব্যবহারকারীদের ক্ষেত্রে monthly spend renewal-এ বেশি সম্পর্কিত, কিন্তু app ব্যবহার না করলে সেই সম্পর্ক দুর্বল—তাহলে Spend × App ব্যবহার interaction feature এই পার্থক্য ধরতে সাহায্য করতে পারে।


দুইটি feature-এর combined effect বোঝাতে interaction তৈরি করা যায়।

```python
df["spend_app_interaction"] = (
    df["monthly_spend"] * df["used_mobile_app_binary"]
)
```

**Formula:** `Interaction = Feature_A * Feature_B`

উদাহরণ: Spend = 50 এবং App usage = 1 হলে interaction = 50। App usage = 0 হলে interaction = 0।

**কখন:** Domain knowledge বলে কোনো feature-এর প্রভাব অন্য feature-এর ওপর নির্ভর করতে পারে।

## 5.5 Ratio feature

**কখন ব্যবহার করবেন:** দুটি পরিমাণের অনুপাত অর্থবহ হলে ব্যবহার করুন—যেমন spend per active month বা debt-to-income। Denominator zero/near-zero হলে কী করবেন ঠিক করুন এবং ratio-টি domain-wise যুক্তিযুক্ত কি না যাচাই করুন।


**Ratio feature কী?**

Ratio হলো একটি পরিমাণকে অন্য একটি পরিমাণ দিয়ে ভাগ করে তৈরি করা তুলনামূলক মাপ। Total spend একা বেশি হতে পারে কারণ customer অনেক মাস active ছিল। Spend per active month বের করলে প্রতি মাসে গড় খরচের ধারণা পাওয়া যায়। Denominator শূন্য বা খুব ছোট হলে ratio অস্বাভাবিক হতে পারে।


```python
df["spend_per_active_month"] = (
    df["monthly_spend"] /
    df["months_active"].replace(0, np.nan)
)
```

**Formula:** `Ratio = Numerator / Denominator`

উদাহরণ: মোট spend = 600, active month = 12

`Spend per active month = 600 / 12 = 50`

Denominator শূন্য হলে division করা যাবে না। তাই zero value আগে handle করতে হবে।

## 5.6 Log transformation

**কখন ব্যবহার করবেন:** Positive, right-skewed feature-এর বড় মানের প্রভাব কমাতে এবং multiplicative relationship-কে সহজ করতে ব্যবহার করুন। Zero/negative value থাকলে সরাসরি `log(x)` নয়; `log1p` বা উপযুক্ত transformation বিবেচনা করুন।


**Log transformation কী?**

Log transformation বড় সংখ্যাগুলোর ব্যবধানকে সংকুচিত করে। উদাহরণস্বরূপ 10 থেকে 20-এর পার্থক্য 10, আর 100 থেকে 110-এর পার্থক্যও 10; log scale-এ relative difference বেশি গুরুত্ব পায়। Right-skewed data-তে কয়েকটি বিশাল value-এর প্রভাব কমাতে এটি সহায়ক হতে পারে।

`ln` হলো natural log—base প্রায় 2.718। `log1p(x)` মানে `ln(1 + x)`; x শূন্য হলেও হিসাব করা যায়।


Log transformation বড় value-কে compress করে এবং right-skew কমাতে সাহায্য করতে পারে।

`log1p(x) = ln(1 + x)`

এখানে:
- `x` = original non-negative value
- `ln` = natural logarithm
- `1 + x` ব্যবহার করায় x = 0 হলেও result defined থাকে

উদাহরণ:
- x = 0 হলে ln(1) = 0
- x = 9 হলে ln(10) ≈ 2.303

```python
df["monthly_spend_log"] = np.log1p(df["monthly_spend"])
```

**কখন:** Non-negative এবং strongly right-skewed feature-এ, যদি transformed distribution model-এর জন্য উপযোগী হয়।

## 5.7 Polynomial features

**কখন ব্যবহার করবেন:** Linear model-এ curved/nonlinear pattern ধরতে squared/cubic বা interaction term যোগ করতে ব্যবহার করুন। Feature scale ও degree নিয়ন্ত্রণ করুন; বেশি degree overfitting এবং multicollinearity বাড়াতে পারে।


**Polynomial feature কী?**

একটি সরল line দিয়ে relationship বোঝানো কঠিন হলে x-এর square বা cube-এর মতো নতুন feature যোগ করা যায়। যেমন বয়স বাড়ার সঙ্গে খরচ প্রথমে বাড়ে, পরে কমে—এটি curved pattern হতে পারে। `age²` model-কে curve ধরার সুযোগ দেয়। তবে feature বেশি হলে model training data মুখস্থ করতে পারে (overfitting)।


Polynomial feature curved relationship model করতে সাহায্য করতে পারে।

যদি x একটি feature হয়:
- First degree: x
- Second degree: x এবং x^2
- Third degree: x, x^2 এবং x^3

দুই feature x ও y-এর degree 2-তে interaction term-ও হতে পারে: `x * y`।

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)

sample = df[["age", "monthly_spend"]].dropna()
poly_array = poly.fit_transform(sample)

poly_names = poly.get_feature_names_out(["age", "monthly_spend"])
poly_df = pd.DataFrame(poly_array, columns=poly_names)
```

**সতর্কতা:** Feature সংখ্যা দ্রুত বাড়ে; overfitting হতে পারে। Validation ও regularization ব্যবহার করুন।

## 5.8 Aggregation feature

**কখন ব্যবহার করবেন:** Customer/product/group-এর historical activity থেকে count, mean, sum, max বা frequency তৈরি করতে ব্যবহার করুন। Prediction-এর সময় যে তথ্য জানা ছিল শুধু সেটিই aggregate করুন; future data ব্যবহার করলে leakage হবে।


```python
plan_average = df.groupby("plan")["monthly_spend"].mean()
```

Group-wise average, count, sum বা median তৈরি করা যায়।

**Target encoding বা target-derived aggregate হলে:** Training fold-এর বাইরে target information ব্যবহার করা যাবে না। Out-of-fold বা training-only approach দরকার।

---

# PART 6 — Categorical Encoding

Machine learning model অনেক সময় text category সরাসরি ব্যবহার করতে পারে না। Encoding category-কে numerical representation-এ রূপান্তর করে।

## 6.1 Binary mapping

**কখন ব্যবহার করবেন:** দুটি category-র feature-কে সরাসরি 0/1-এ রূপান্তর করতে ব্যবহার করুন, যেমন Yes=1, No=0। Mapping-এ unknown বা missing category কী হবে তা স্পষ্ট করুন।


```python
df["app_encoded"] = df["used_mobile_app"].map({
    "No": 0,
    "Yes": 1
})
```

Unknown label থাকলে map-এর ফল NaN হতে পারে। তাই mapping-এর আগে unique category পরীক্ষা করুন।

## 6.2 One-Hot Encoding

**কখন ব্যবহার করবেন:** Nominal category-তে কোনো স্বাভাবিক order নেই—যেমন city, color, plan type—এমন হলে ব্যবহার করুন। Category সংখ্যা খুব বেশি হলে feature dimension বেড়ে যায়; frequency/target encoding বা rare-category grouping বিবেচনা করুন।


**One-Hot Encoding কী?**

একটি category column-কে একাধিক 0/1 column-এ ভেঙে ফেলা হয়। ধরুন Plan-এর মান Basic, Standard, Premium। তাহলে প্রতিটি plan-এর জন্য একটি indicator column: সেই row-তে category মিললে 1, না মিললে 0। এতে model ভুল করে ভাববে না যে Premium-এর সংখ্যাগত মান Basic-এর চেয়ে দ্বিগুণ।


প্রতিটি category-এর জন্য আলাদা 0/1 column তৈরি হয়।

```python
plan_dummies = pd.get_dummies(
    df["plan"],
    prefix="plan",
    dtype=int
)
```

উদাহরণ:
- Basic: `[1, 0, 0]`
- Premium: `[0, 1, 0]`
- Standard: `[0, 0, 1]`

**কখন:** Unordered category যেমন city, colour, plan type।

### Drop-first এবং dummy variable trap

**কখন ব্যবহার করবেন:** সব category-র dummy একসঙ্গে থাকলে linear model-এ perfect multicollinearity তৈরি হতে পারে—বিশেষত intercept-সহ unregularized linear regression-এ। Reference category বাদ দেওয়া তখন কাজে লাগে; তবে tree-based model-এ সাধারণত একই প্রয়োজন নেই।


```python
pd.get_dummies(df["plan"], drop_first=True, dtype=int)
```

যদি তিনটি category-এর তিনটি dummy এবং intercept একসঙ্গে linear model-এ থাকে, একটি column অন্যগুলোর সঙ্গে perfectly dependent হতে পারে। Reference category বাদ দিলে এই perfect dependency এড়ানো যায়।

Tree-based model-এ সব dummy রাখা অনেক সময় ঠিক থাকে; সব ক্ষেত্রে drop-first বাধ্যতামূলক নয়।

## 6.3 Ordinal Encoding

**কখন ব্যবহার করবেন:** Category-গুলোর বাস্তব ও নির্দিষ্ট order থাকলে ব্যবহার করুন—যেমন Low < Medium < High। Nominal category-তে arbitrary number দেবেন না; এতে মিথ্যা order তৈরি হবে।


**Ordinal Encoding কী?**

যখন category-গুলোর স্বাভাবিক ক্রম আছে, তখন সেই ক্রমকে সংখ্যা দিয়ে প্রকাশ করা হয়। Low < Medium < High হলে 0 < 1 < 2 দেওয়া যুক্তিযুক্ত। কিন্তু North, South, East, West-এর স্বাভাবিক numerical order নেই; সেখানে 0,1,2,3 দিলে মিথ্যা order তৈরি হতে পারে।


যখন category-এর প্রকৃত order আছে তখন ব্যবহার করুন।

```python
from sklearn.preprocessing import OrdinalEncoder

ordered = pd.DataFrame({
    "satisfaction": ["Low", "Medium", "High", "Low", "High"]
})

encoder = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]]
)

ordered["satisfaction_encoded"] = encoder.fit_transform(
    ordered[["satisfaction"]]
)
```

Mapping:
- Low = 0
- Medium = 1
- High = 2

City বা colour-এর মতো unordered category-তে arbitrary rank দেওয়া উচিত নয়।

## 6.4 Frequency Encoding

**কখন ব্যবহার করবেন:** অনেক unique category থাকলে এবং category-র frequency predictive signal হতে পারে—এমন ক্ষেত্রে category-কে তার count/proportion দিয়ে প্রকাশ করতে ব্যবহার করুন। Train set থেকে mapping শিখুন; unseen category-র fallback ঠিক রাখুন।


**Frequency Encoding কী?**

প্রতিটি category-কে dataset-এ সেটি কতবার এসেছে বা মোট row-এর কত অংশ—সেই সংখ্যা দিয়ে replace করা হয়। যেমন 100 customer-এর মধ্যে 40 জন Basic plan হলে Basic-এর frequency 0.40। এতে অনেক category-র column না বানিয়েও category-র commonness বোঝানো যায়।


কোন category কতবার এসেছে বা মোটের কত অংশ, সেটি দিয়ে category replace করা হয়।

`Frequency(category) = category count / total row count`

উদাহরণ: 100 row-এর মধ্যে Basic 40 বার:

`Frequency(Basic) = 40 / 100 = 0.40`

```python
city_frequency = df["city"].value_counts(normalize=True)
df["city_frequency"] = df["city"].map(city_frequency)
```

High-cardinality feature-এ কখনও সহায়ক। Train data থেকে mapping তৈরি করুন এবং unseen category-এর জন্য fallback নির্ধারণ করুন।

## 6.5 Target Encoding

**কখন ব্যবহার করবেন:** High-cardinality category-তে category-র সঙ্গে target-এর সম্পর্ক কাজে লাগাতে ব্যবহার করতে পারেন। এটি leakage/overfitting-এর ঝুঁকিপূর্ণ; out-of-fold encoding, smoothing এবং শুধু training fold-এ fit করা জরুরি।


**Target Encoding কী?**

প্রতিটি category-কে সেই category-এর target-এর গড় দিয়ে replace করা হয়। যেমন Premium plan-এর customer-দের 80% renew করলে Premium-এর encoded value হতে পারে 0.80। এটি target-এর সঙ্গে category-র সম্পর্ক সরাসরি ব্যবহার করে, তাই leakage-এর ঝুঁকি খুব বেশি—সঠিক out-of-fold পদ্ধতি জরুরি।


কোন category-এর target average দিয়ে category replace করা হয়।

`Target encoding(category) = ওই category-এর target-এর average`

উদাহরণ: Category A-এর target `[1, 0, 1, 1]`

`Average target = (1 + 0 + 1 + 1) / 4 = 0.75`

এটি leakage ও overfitting তৈরি করতে পারে। তাই full dataset-এ আগে target average হিসাব করবেন না। Cross-validation/out-of-fold target encoding বা উপযুক্ত encoder ব্যবহার করুন।

---

# PART 7 — Feature Scaling

Scaling numerical feature-এর scale/range পরিবর্তন করে। Distance-based, gradient-based এবং regularized model-এ এটি গুরুত্বপূর্ণ হতে পারে।

## 7.1 Standardization / StandardScaler

**কখন ব্যবহার করবেন:** Feature-গুলোর scale আলাদা এবং model distance/gradient/regularization-এ sensitive হলে—যেমন Logistic Regression, SVM, KNN, PCA বা neural network—ব্যবহার করুন। Tree-based model-এ সাধারণত বাধ্যতামূলক নয়।


**Scaling কেন দরকার?**

ধরুন একটি feature হলো বয়স (20–60), আরেকটি হলো বার্ষিক আয় (20,000–100,000)। Distance বা gradient-ভিত্তিক model বড় সংখ্যার feature-কে অযথা বেশি গুরুত্ব দিতে পারে। Scaling feature-গুলোকে তুলনাযোগ্য scale-এ আনে।

**Standardization কী করে?** Training data-এর Mean বাদ দিয়ে SD দিয়ে ভাগ করে। ফলে training feature-এর mean প্রায় 0 এবং SD প্রায় 1 হয়। এটি value-কে 0–1-এ আটকে রাখে না।


**Formula:**

`z = (x - mean) / standard_deviation`

এখানে:
- `x` = original value
- `mean` = training feature-এর mean
- `standard_deviation` = training feature-এর SD
- `z` = standardized value

উদাহরণ:
- x = 70
- mean = 50
- SD = 10

`z = (70 - 50) / 10 = 2`

অর্থাৎ 70 হলো mean-এর 2 SD ওপরে।

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**কখন:** Logistic Regression, regularized linear model, SVM, KNN, K-Means, PCA, neural network ইত্যাদিতে সাধারণত বিবেচনা করা হয়।

**সাধারণত প্রয়োজন হয় না:** Decision Tree, Random Forest এবং অনেক tree boosting model-এ।

## 7.2 Min-Max Scaling

**কখন ব্যবহার করবেন:** Feature-কে নির্দিষ্ট range—সাধারণত 0 থেকে 1—এ আনতে ব্যবহার করুন, যেমন neural network বা distance-based workflow-তে। Extreme outlier থাকলে অধিকাংশ data খুব সংকুচিত হয়ে যেতে পারে।


**Min-Max Scaling কী?**

Training data-এর সবচেয়ে ছোট value-কে 0 এবং সবচেয়ে বড় value-কে 1-এ map করে; মাঝের value অনুপাতে বসে। কল্পনা করুন 10 থেকে 50-এর একটি ruler-কে 0 থেকে 1 ruler-এ রূপান্তর করা হচ্ছে। Outlier থাকলে বেশিরভাগ value একটি ছোট interval-এ চেপে যেতে পারে।


**Formula:**

`x_scaled = (x - x_min) / (x_max - x_min)`

এখানে:
- `x` = original value
- `x_min` = training data-এর minimum
- `x_max` = training data-এর maximum
- `x_scaled` = scaled value

উদাহরণ: x = 30, min = 10, max = 50

`x_scaled = (30 - 10) / (50 - 10) = 20 / 40 = 0.5`

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Training data সাধারণত 0–1 range-এ যায়। Test data training range-এর বাইরে হলে scaled value 0-এর নিচে বা 1-এর ওপরে হতে পারে।

## 7.3 Robust Scaling

**কখন ব্যবহার করবেন:** Numerical feature-এ extreme outlier আছে এবং scaling দরকার—এমন হলে median ও IQR-ভিত্তিক scaling ব্যবহার করুন। এটি outlier মুছে দেয় না; শুধু scale নির্ধারণে তাদের প্রভাব কমায়।


**Robust Scaling কী?**

Mean ও SD-এর বদলে Median ও IQR ব্যবহার করে। Median হলো মাঝের অবস্থান; IQR হলো মাঝের 50% data-এর spread। তাই কয়েকটি extreme value থাকলেও center ও scale তুলনামূলকভাবে কম নড়ে।


**Formula:**

`x_robust = (x - median) / IQR`

এখানে:
- `median` = training data-এর median
- `IQR` = Q3 - Q1
- `x` = original value

উদাহরণ: x = 30, median = 20, IQR = 10

`x_robust = (30 - 20) / 10 = 1`

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Outlier থাকলে StandardScaler-এর তুলনায় কম প্রভাবিত হতে পারে।

## 7.4 Row Normalization

**কখন ব্যবহার করবেন:** প্রতিটি row-কে unit norm-এ আনতে ব্যবহার করুন যখন row-র absolute magnitude নয়, feature composition/direction গুরুত্বপূর্ণ—যেমন text vector বা cosine similarity। সাধারণ tabular customer data-তে এটি অকারণে ব্যবহার করবেন না।


**Row Normalization কী?**

প্রতিটি row-এর সংখ্যাগুলোকে এমনভাবে scale করা হয় যাতে row/vector-এর দৈর্ঘ্য (norm) 1 হয়। `[3, 4]` vector-এর দৈর্ঘ্য 5; ভাগ করলে `[0.6, 0.8]` পাওয়া যায়। এতে vector-এর direction বা অনুপাত থাকে, কিন্তু overall magnitude বাদ যায়।


StandardScaler column-wise কাজ করে; Normalizer প্রতিটি row/vector-এর ওপর কাজ করে।

L2 norm:

`L2 norm = sqrt(x1^2 + x2^2 + ... + xn^2)`

প্রতিটি value:

`normalized_xi = xi / L2_norm`

উদাহরণ: vector `[3, 4]`

`L2 norm = sqrt(3^2 + 4^2) = sqrt(25) = 5`

Normalized vector = `[3/5, 4/5] = [0.6, 0.8]`

```python
from sklearn.preprocessing import Normalizer

normalizer = Normalizer(norm="l2")
X_train_normalized = normalizer.fit_transform(X_train)
X_test_normalized = normalizer.transform(X_test)
```

Text/vector similarity-তে কাজে লাগে। সাধারণ tabular dataset-এ default হিসেবে ব্যবহার করবেন না।

### Scaling comparison

| Technique | কী ব্যবহার করে | কখন বিবেচনা করবেন |
|---|---|---|
| StandardScaler | Mean ও SD | সাধারণ scale-sensitive model |
| MinMaxScaler | Minimum ও maximum | নির্দিষ্ট bounded range দরকার |
| RobustScaler | Median ও IQR | Outlier প্রভাব ফেলছে |
| Normalizer | প্রতিটি row-এর vector norm | Vector direction/similarity গুরুত্বপূর্ণ |
| No scaling | কোনো পরিবর্তন নয় | অনেক tree-based model |

**Leakage rule:** Scaler শুধু training data-তে fit করবেন। Test data-তে শুধু `transform()` করবেন।

---

# PART 8 — Feature Selection এবং Statistical Tests

Feature selection অপ্রয়োজনীয় বা কম উপকারী input কমাতে সাহায্য করে। Statistical test association সম্পর্কে evidence দিতে পারে, কিন্তু p-value একা predictive value প্রমাণ করে না।

## 8.1 Pearson Correlation

**কখন ব্যবহার করবেন:** দুটি numerical feature-এর linear association মাপতে বা redundant feature শনাক্তের প্রাথমিক ধাপে ব্যবহার করুন। Outlier ও nonlinear relationship ফলকে প্রভাবিত করতে পারে।


আগের Pearson formula এখানে প্রযোজ্য। Numerical বনাম numerical linear association-এর জন্য ব্যবহার করুন। Binary 0/1 target-এর সঙ্গে Pearson correlation point-biserial correlation-এর সমতুল্য।

```python
numeric = df.select_dtypes(include="number")
corr = numeric.corr(method="pearson")
corr["renewed"].sort_values(ascending=False)
```

## 8.2 Spearman Correlation

**কখন ব্যবহার করবেন:** দুটি variable-এর monotonic relationship মাপতে ব্যবহার করুন, বিশেষত data skewed, ordinal, বা relationship nonlinear কিন্তু ধারাবাহিকভাবে বাড়ে/কমে—এমন হলে।


**Spearman কী বোঝায়?**

Spearman raw number-এর বদলে rank-এর সম্পর্ক দেখে। X-এর মান বাড়লে Y-ও নিয়মিত বাড়ে কি না—যদিও সম্পর্কটি সরলরেখার মতো না হয়—তা ধরতে পারে। যেমন X দ্বিগুণ হলে Y সবসময় দ্বিগুণ না হলেও Y ধারাবাহিকভাবে বাড়লে Spearman উচ্চ হতে পারে।


Spearman raw value নয়, rank ব্যবহার করে।

**ধারণা:** প্রতিটি column-এর value-কে rank-এ রূপান্তর করে Pearson correlation-এর মতো সম্পর্ক মাপা হয়।

উদাহরণ:
- X values: `[10, 30, 20]`
- X ranks: `[1, 3, 2]`

Y-এর rank-ও একইভাবে বের করা হয়। এরপর rank-এর correlation হিসাব হয়।

**কখন:** Relationship monotonic কিন্তু linear নাও হতে পারে, অথবা rank-based analysis বেশি উপযোগী হলে।

```python
spearman = numeric.corr(method="spearman")
spearman["renewed"].sort_values(ascending=False)
```

## 8.3 Chi-Square Test

**কখন ব্যবহার করবেন:** দুটি categorical variable-এর মধ্যে association আছে কি না পরীক্ষা করতে ব্যবহার করুন, যেমন plan type ও renewal status। Independent observations এবং যথেষ্ট expected cell count দরকার; খুব sparse table হলে exact/alternative test বিবেচনা করুন।


**Chi-Square test কী?**

দুইটি categorical variable স্বাধীন (একটির category জানলে অন্যটি সম্পর্কে বাড়তি তথ্য পাওয়া যায় না) কি না, সেটি পরীক্ষা করে। বাস্তবে প্রতিটি category combination-এ যত count দেখা গেছে, independent হলে যত count আশা করতাম—এই দুইয়ের পার্থক্য মাপে।

**Observed count:** টেবিলে বাস্তবে পাওয়া সংখ্যা। **Expected count:** independence ধরে হিসাব করলে যে সংখ্যা আশা করা হয়। পার্থক্য যত বড়, independence-এর সঙ্গে data তত কম সামঞ্জস্যপূর্ণ হতে পারে।


দুইটি categorical variable-এর মধ্যে association আছে কি না পরীক্ষা করে।

```python
from scipy.stats import chi2_contingency

table = pd.crosstab(df["plan"], df["used_mobile_app"])

chi2_stat, p_value, dof, expected = chi2_contingency(table)

print(chi2_stat, p_value, dof)
```

**মূল ধারণা:**

`Chi-square = Σ((Observed - Expected)^2 / Expected)`

এখানে:
- `Observed` = বাস্তবে দেখা count
- `Expected` = দুই variable independent হলে প্রত্যাশিত count
- `Σ` = সব cell-এর contribution যোগ

Expected count-এর ধারণা:

`Expected cell count = (row total * column total) / grand total`

ছোট উদাহরণ:
- Row total = 40
- Column total = 30
- Grand total = 100

`Expected = (40 * 30) / 100 = 12`

p-value ছোট হলে independence assumption-এর বিরুদ্ধে evidence পাওয়া যায়। এটি causation বা model performance প্রমাণ করে না। Expected cell count খুব ছোট হলে test-এর assumptions যাচাই করুন।

## 8.4 P-value

**কখন ব্যবহার করবেন:** কোনো নির্দিষ্ট statistical test-এর null hypothesis ধরে observed result বা আরও extreme result কতটা অস্বাভাবিক তা বুঝতে ব্যবহার করুন। এটি effect size, hypothesis সত্য হওয়ার probability, বা practical importance নয়।


**P-value কী?**

প্রথমে একটি null hypothesis ধরা হয়—যেমন plan এবং app usage-এর মধ্যে association নেই। P-value হলো এই null hypothesis সত্য ধরে নিলে, এখনকার মতো বা এর চেয়েও বেশি extreme ফল পাওয়ার সম্ভাবনা। এটি null hypothesis সত্য হওয়ার সম্ভাবনা নয়, এবং effect কত বড় তাও বলে না।


P-value হলো null hypothesis সত্য ধরে নেওয়া হলে observed result-এর সমান বা আরও extreme result পাওয়ার probability।

এটি **null hypothesis সত্য হওয়ার probability নয়**।

সাধারণভাবে:
- ছোট p-value: null hypothesis-এর বিরুদ্ধে evidence বেশি
- বড় p-value: null hypothesis-এর বিরুদ্ধে যথেষ্ট evidence পাওয়া যায়নি

`0.05` একটি প্রচলিত threshold, universal rule নয়। Multiple testing, sample size এবং practical effect size বিবেচনা করুন।

## 8.5 ANOVA

**কখন ব্যবহার করবেন:** তিন বা তার বেশি independent group-এর mean তুলনা করতে ব্যবহার করুন, যেমন তিনটি plan group-এর average spend। Assumptions—independence, residual distribution ও variance—যাচাই করুন; significant result হলে কোন group আলাদা তা post-hoc test দিয়ে দেখুন।


**ANOVA কী?**

ANOVA তিন বা তার বেশি group-এর average তুলনা করে। কল্পনা করুন তিনটি classroom-এর average marks তুলনা করছেন। Class-গুলোর average একে অপরের থেকে যতটা আলাদা, সেটিকে প্রতিটি class-এর ভেতরের marks-এর ছড়ানোর সঙ্গে তুলনা করা হয়। Group-গুলোর পার্থক্য ভেতরের noise-এর তুলনায় বড় হলে F-statistic বড় হয়।


ANOVA তিন বা তার বেশি group-এর mean তুলনা করতে ব্যবহৃত হয়।

```python
from scipy.stats import f_oneway

basic = df.loc[df["plan"] == "Basic", "monthly_spend"].dropna()
standard = df.loc[df["plan"] == "Standard", "monthly_spend"].dropna()
premium = df.loc[df["plan"] == "Premium", "monthly_spend"].dropna()

f_stat, p_value = f_oneway(basic, standard, premium)
```

**মূল ধারণা:**

`F = Between-group variation / Within-group variation`

- Between-group variation: group mean-গুলোর পার্থক্য কত বড়
- Within-group variation: একই group-এর ভেতরে value কতটা ছড়ানো

F বড় হলে group mean-এর পার্থক্য within-group noise-এর তুলনায় বড় হতে পারে।

ANOVA significant হলে অন্তত একটি group mean আলাদা হওয়ার evidence থাকে; কোন কোন group আলাদা তা জানতে post-hoc test দরকার। Independence, residual normality এবং variance assumptions বিবেচনা করুন।

## 8.6 Mutual Information (MI)

**কখন ব্যবহার করবেন:** Numerical বা categorical feature-এর সঙ্গে target-এর যেকোনো ধরনের dependency খুঁজতে ব্যবহার করুন, বিশেষত nonlinear association থাকতে পারে। MI association বোঝায়, causation নয়; score estimate sample size ও settings-এর ওপর নির্ভর করে।


**Mutual Information কী?**

একটি feature জানার পর target সম্পর্কে অনিশ্চয়তা কতটা কমে—MI সেটি মাপে। উদাহরণ: weather জানলে picnic হবে কি না সম্পর্কে কিছু ধারণা পাওয়া যায়। Feature target সম্পর্কে যত বেশি তথ্য দেয়, MI তত বেশি হতে পারে। এটি শুধু straight-line relationship-এর মধ্যে সীমাবদ্ধ নয়।


Mutual Information feature ও target-এর মধ্যে dependency কতটা তা মাপে। এটি nonlinear dependency-ও ধরতে পারে।

**Formula-এর ধারণা:**

`MI(X, Y) = Σ p(x, y) * log( p(x, y) / (p(x) * p(y)) )`

এখানে:
- `X`, `Y` = দুইটি variable
- `p(x, y)` = joint probability
- `p(x)`, `p(y)` = marginal probability
- `log` = logarithm
- `Σ` = সম্ভাব্য সব value pair-এর ওপর যোগ

সহজ ভাষায়: X জানা থাকলে Y সম্পর্কে uncertainty কতটা কমে, MI তা মাপে।

```python
from sklearn.feature_selection import mutual_info_classif

# X এবং y আগে তৈরি করতে হবে; categorical feature encode করতে হবে
mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
```

**সতর্কতা:** MI score association বোঝায়, causation নয়। Feature selection training data-তেই করতে হবে।

## 8.7 VIF — Variance Inflation Factor

**কখন ব্যবহার করবেন:** Regression model-এ predictors একে অন্যের সঙ্গে কতটা collinear তা পরীক্ষা করতে ব্যবহার করুন। এটি target prediction power বা causal importance মাপে না; correlated feature থাকলে domain knowledge দিয়ে সিদ্ধান্ত নিন।


**Multicollinearity কী?**

যখন input feature-গুলো একে অপরের সঙ্গে খুব বেশি সম্পর্কিত, তখন কোন feature-এর নিজস্ব contribution কত তা আলাদা করে বোঝা কঠিন হতে পারে। যেমন বাড়ির area এবং bedroom সংখ্যা প্রায় একই তথ্য বহন করতে পারে।

**VIF কী বোঝায়?** একটি feature-কে বাকি feature দিয়ে কতটা predict করা যায়, তা দেখে coefficient-এর variance কতটা inflate হতে পারে তার একটি সূচক। VIF causal effect বা model accuracy মাপে না।


VIF দেখে কোনো feature অন্য input feature-গুলোর সঙ্গে কতটা linearly explainable।

**Formula:**

`VIF = 1 / (1 - R_squared)`

এখানে:
- `R_squared` = ওই feature-কে অন্য feature দিয়ে predict করার regression R-squared
- `VIF` = variance inflation factor

উদাহরণ:
- R-squared = 0.80

`VIF = 1 / (1 - 0.80) = 1 / 0.20 = 5`

অর্থাৎ অন্য feature-গুলোর সঙ্গে linear relationship থাকার কারণে coefficient variance inflation হতে পারে।

**কখন:** Linear regression-এর মতো coefficient interpretation গুরুত্বপূর্ণ হলে multicollinearity investigate করতে।

VIF threshold নিয়ে বিভিন্ন convention আছে; কোনো এক threshold-কে universal law ভাববেন না।

---

# PART 9 — Train, Validation এবং Test Split

Model-এর performance সঠিকভাবে মাপার জন্য data ভাগ করতে হয়।

- Training set: Model শেখে এবং preprocessing parameter fit হয়।
- Validation set: Model/parameter নির্বাচন ও tuning-এ সাহায্য করে।
- Test set: Final unseen evaluation-এর জন্য; বারবার tuning-এ ব্যবহার করা উচিত নয়।

## 9.1 Basic random split

**কখন ব্যবহার করবেন:** IID বা independent-and-identically-distributed ধরনের data হলে train ও test-এ random split ব্যবহার করুন। একই user/group বা সময়ভিত্তিক dependency থাকলে random split optimistic score দিতে পারে—তখন group/time split নিন।


**Train/Test split কী?**

একটি অংশ model-কে শেখানোর জন্য (training), আরেকটি অংশ শেখার সময় না দেখানোর জন্য (test) আলাদা রাখা হয়। পরীক্ষার আগে প্রশ্ন না দেখে practice করা আর পরে নতুন প্রশ্নে নিজের দক্ষতা যাচাই করার মতো। Test set হলো সেই unseen পরীক্ষা।


```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=["renewed", "customer_id"])
y = df["renewed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
```

`test_size=0.20` মানে 20% data test set-এ যাবে।

## 9.2 Stratified split

**কখন ব্যবহার করবেন:** Classification target imbalanced হলে এবং train/test-এ class proportion প্রায় একই রাখতে চাইলে ব্যবহার করুন। খুব rare class-এর sample অল্প হলে split-এর আগে পর্যাপ্ত sample আছে কি না নিশ্চিত করুন।


**Stratification কী?**

যদি target-এ class 0 অনেক বেশি এবং class 1 কম থাকে, random split-এ test set-এ minority class খুব কম বা একেবারেই না-ও থাকতে পারে। Stratified split train ও test-এ class proportion প্রায় একই রাখে।


Classification-এ class proportion train ও test-এ কাছাকাছি রাখতে সাহায্য করে।

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
```

উদাহরণ: Dataset-এ 80% class 0 এবং 20% class 1 থাকলে stratification split-এও অনুপাতটি বজায় রাখতে চেষ্টা করে।

## 9.3 Group-based split

**কখন ব্যবহার করবেন:** একই ব্যক্তি, রোগী, customer, device বা প্রতিষ্ঠান থেকে একাধিক row থাকলে group leakage ঠেকাতে ব্যবহার করুন। একই group যেন train ও test—দুই জায়গায় না যায়।


**Group split কেন?**

একই ব্যক্তির একাধিক record থাকলে তার কিছু record train এবং কিছু test-এ গেলে model সেই ব্যক্তিকে আগেই দেখে ফেলতে পারে। এটি বাস্তব unseen-person performance-কে অতিরিক্ত ভালো দেখায়। Group split পুরো ব্যক্তিকে এক পাশেই রাখে।


একই customer/patient/device-এর একাধিক row থাকলে একই group train এবং test-এ চলে গেলে leakage হতে পারে।

`GroupShuffleSplit` বা `GroupKFold` ব্যবহার করুন, যাতে group আলাদা থাকে।

## 9.4 Time-based split

**কখন ব্যবহার করবেন:** ভবিষ্যতের সময়ের data predict করতে হলে chronological split ব্যবহার করুন—পুরোনো data train, পরের সময় validation/test। Random shuffle করে future information অতীতে ঢুকতে দেবেন না।


**Time-based split কী?**

সময়-নির্ভর problem-এ পুরোনো record দিয়ে model train করে পরের সময়ের record-এ test করতে হয়। ভবিষ্যতের তথ্য দিয়ে অতীত predict করা বাস্তব ব্যবহারে সম্ভব নয়। তাই chronology বজায় রাখা জরুরি।


Forecasting বা time-dependent data-তে অতীত দিয়ে ভবিষ্যৎ predict করতে হবে। Chronological split ব্যবহার করুন; random split future information training-এ ঢুকিয়ে দিতে পারে।

## 9.5 Lag feature

**কখন ব্যবহার করবেন:** Time-series-এ আগের দিনের/মাসের value দিয়ে পরের সময় predict করতে ব্যবহার করুন। Shift ঠিক আছে কি না যাচাই করুন এবং prediction origin-এর পরের value যেন feature-এ না আসে।


```python
df_time = df_time.sort_values("timestamp")

df_time["previous_value"] = df_time["value"].shift(1)

df_time["previous_3_period_average"] = (
    df_time["value"].shift(1).rolling(window=3).mean()
)
```

`shift(1)` আগের row-এর value আনে। `rolling(window=3).mean()` তিনটি observation-এর moving average হিসাব করে। `shift(1)` আগে দেওয়ায় বর্তমান target value নিজের feature-এ ঢোকার ঝুঁকি কমে।

---

# PART 10 — Data Leakage

Data leakage হলো prediction-এর সময় যে information পাওয়া যাবে না, সেটি training বা evaluation-এ ব্যবহার করা।

এতে test score অস্বাভাবিক ভালো হতে পারে, কিন্তু বাস্তবে model ব্যর্থ হতে পারে।

সাধারণ ভুল:
- Full dataset-এ scaler fit করা।
- Full dataset-এর median দিয়ে missing value পূরণ করা।
- Split করার আগে target দেখে feature selection করা।
- Split-এর আগে oversampling করা।
- Past predict করতে future information ব্যবহার করা।
- Target-derived category average একই row-এর target ব্যবহার করে তৈরি করা।

**Golden rule:** যে transformation data থেকে কিছু শেখে, সেটি training data-তেই fit হবে।

সঠিক workflow:

1. X এবং y আলাদা করুন।
2. Train/test split করুন।
3. Imputer, encoder, scaler training data-তে fit করুন।
4. Test data-তে শুধু transform করুন।
5. Feature selection ও resampling cross-validation-এর training fold-এর ভেতরে রাখুন।

---

# PART 11 — Pipeline এবং ColumnTransformer

Pipeline preprocessing ও model-কে এক workflow-তে রাখে। এতে leakage কমে এবং একই transformation পুনরায় প্রয়োগ করা সহজ হয়।

## 11.1 Numerical ও categorical pipeline

**কখন ব্যবহার করবেন:** একই preprocessing নিয়ম বারবার নিরাপদে প্রয়োগ করতে, cross-validation করতে, এবং train/test leakage কমাতে scikit-learn Pipeline ও ColumnTransformer ব্যবহার করুন। Production inference-এও একই fitted pipeline ব্যবহার করুন।


```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

numeric_features = ["age", "monthly_spend", "months_active", "support_tickets"]
categorical_features = ["plan", "city", "used_mobile_app"]

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

model_pipeline.fit(X_train, y_train)

predictions = model_pipeline.predict(X_test)
```

`handle_unknown="ignore"` prediction-time data-তে training-এ না দেখা category এলে error এড়াতে সাহায্য করে।

**কেন Pipeline ব্যবহার করবেন:**
- Train-only fitting সহজ হয়।
- Cross-validation-এ প্রতিটি fold-এর preprocessing আলাদা fit হয়।
- একই preprocessing inference-time-এ পুনরায় প্রয়োগ করা যায়।
- Code পরিষ্কার ও reproducible হয়।

---

# PART 12 — Model Evaluation Metrics

Metric নির্বাচন problem type এবং business cost-এর ওপর নির্ভর করে।

## 12.1 Confusion Matrix

**কখন ব্যবহার করবেন:** Classification model কোন class-কে কোন class ভেবেছে এবং FP/FN কোথায় হচ্ছে বুঝতে ব্যবহার করুন। বিশেষত class imbalance বা ভুলের cost অসমান হলে এটি accuracy-এর চেয়ে বেশি তথ্য দেয়।


**Confusion Matrix কী?**

এটি actual class এবং model-এর predicted class পাশাপাশি রেখে count করে। Model কোথায় ঠিক করেছে এবং কোথায় ভুল করেছে তা চার ভাগে দেখা যায়: TP, TN, FP, FN। শুধু accuracy দেখার চেয়ে ভুলের ধরন বোঝা যায়।


Binary classification-এ চারটি outcome:

- TP: Actual positive, predicted positive
- TN: Actual negative, predicted negative
- FP: Actual negative, predicted positive
- FN: Actual positive, predicted negative

উদাহরণ:
- TP = 40
- TN = 50
- FP = 10
- FN = 5

Total = `40 + 50 + 10 + 5 = 105`

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)
print(cm)
```

## 12.2 Accuracy

**কখন ব্যবহার করবেন:** সব class-এর ভুলের cost কাছাকাছি এবং class distribution মোটামুটি balanced হলে overall correctness-এর সহজ summary হিসেবে ব্যবহার করুন। Imbalanced dataset-এ accuracy একা ব্যবহার করবেন না।


**Accuracy কী?**

মোট prediction-এর মধ্যে কতগুলো সঠিক হয়েছে তার অনুপাত। 100টি prediction-এর 90টি ঠিক হলে accuracy 90%। কিন্তু 95% customer যদি renew না করে, সবসময় “renew করবে না” বললেও 95% accuracy পাওয়া যেতে পারে—তাই class imbalance-এ সাবধান।


`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

উদাহরণ:

`Accuracy = (40 + 50) / 105 = 0.8571 = 85.71%`

**কখন:** Class মোটামুটি balanced এবং FP/FN-এর cost কাছাকাছি হলে।

**সতর্কতা:** Imbalanced data-তে accuracy misleading হতে পারে।

## 12.3 Precision

**কখন ব্যবহার করবেন:** Positive prediction করলে তার কত অংশ সত্যি positive—এটি গুরুত্বপূর্ণ হলে ব্যবহার করুন; যেমন false alarm কমানো দরকার।


**Precision কী?**

Model যাদের positive বলেছে, তাদের মধ্যে সত্যিকারের positive কতজন—এটাই precision। কল্পনা করুন model 10 জনকে fraud সন্দেহ করল; তাদের মধ্যে 8 জন সত্যিই fraud হলে precision 80%। False alarm কমানো জরুরি হলে precision গুরুত্বপূর্ণ।


`Precision = TP / (TP + FP)`

উদাহরণ:

`Precision = 40 / (40 + 10) = 0.80 = 80%`

Model যাদের positive বলেছে, তাদের মধ্যে 80% সত্যিই positive।

**কখন:** False Positive কমানো গুরুত্বপূর্ণ হলে।

## 12.4 Recall / Sensitivity

**কখন ব্যবহার করবেন:** বাস্তব positive case-এর কত অংশ model ধরতে পারছে—এটি গুরুত্বপূর্ণ হলে ব্যবহার করুন; যেমন রোগ screening বা fraud detection-এ miss কমানো দরকার।


**Recall কী?**

বাস্তবে যত positive case ছিল, model তার মধ্যে কতগুলো খুঁজে পেয়েছে—এটাই recall। 10টি আসল রোগী/জালিয়াতির মধ্যে model 9টি ধরলে recall 90%। কোনো positive case মিস করা বিপজ্জনক হলে recall গুরুত্বপূর্ণ।


`Recall = TP / (TP + FN)`

উদাহরণ:

`Recall = 40 / (40 + 5) = 0.8889 = 88.89%`

Actual positive-এর মধ্যে model কতগুলো ধরতে পেরেছে।

**কখন:** False Negative কমানো গুরুত্বপূর্ণ হলে।

## 12.5 Specificity

**কখন ব্যবহার করবেন:** বাস্তব negative case-এর কত অংশ সঠিকভাবে negative শনাক্ত হচ্ছে—এটি গুরুত্বপূর্ণ হলে ব্যবহার করুন; false positive কমানোর প্রয়োজন থাকলে বিশেষভাবে দেখুন।


**Specificity কী?**

বাস্তবে যত negative case ছিল, model তার মধ্যে কতগুলোকে সঠিকভাবে negative বলেছে—এটাই specificity। এটি false positive এড়ানোর ক্ষমতা বোঝায়।


`Specificity = TN / (TN + FP)`

উদাহরণ:

`Specificity = 50 / (50 + 10) = 0.8333 = 83.33%`

Actual negative-এর মধ্যে model কতগুলো সঠিকভাবে negative বলেছে।

## 12.6 F1-score

**কখন ব্যবহার করবেন:** Precision ও Recall—দুটিই গুরুত্বপূর্ণ এবং একটিকে বেশি গুরুত্ব দিতে চান না—এমন হলে harmonic mean হিসেবে ব্যবহার করুন। এটি true negative বিবেচনা করে না; প্রয়োজন অনুযায়ী অন্য metric-ও দেখুন।


**F1-score কী?**

Precision ও Recall-এর মধ্যে ভারসাম্য বোঝানোর একটি score। এটি arithmetic mean নয়; harmonic mean, তাই precision বা recall-এর কোনো একটি খুব কম হলে F1-ও কমে যায়। দুই দিকই গুরুত্বপূর্ণ হলে এটি কাজে লাগে।


`F1 = 2 * (Precision * Recall) / (Precision + Recall)`

উদাহরণ:
- Precision = 0.80
- Recall = 0.8889

`F1 ≈ 2 * 0.80 * 0.8889 / (0.80 + 0.8889) ≈ 0.8421`

Precision এবং Recall-এর harmonic mean। দুটিকে একসঙ্গে বিবেচনা করতে সহায়ক।

## 12.7 ROC-AUC

**কখন ব্যবহার করবেন:** সব সম্ভাব্য threshold জুড়ে positive-কে negative-এর ওপরে rank করার ক্ষমতা তুলনা করতে ব্যবহার করুন। Strong class imbalance ও rare positive হলে Precision-Recall curve/Average Precision-ও দেখুন।


**ROC-AUC কী?**

Classification model সাধারণত probability/score দেয়; threshold বদলালে positive/negative prediction বদলায়। ROC curve বিভিন্ন threshold-এ true positive rate ও false positive rate-এর trade-off দেখায়। AUC সেই curve-এর নিচের area—ranking quality-এর একটি সারাংশ।


ROC curve বিভিন্ন classification threshold-এ:
- TPR = Recall
- FPR = FP / (FP + TN)

দেখায়।

AUC হলো ROC curve-এর নিচের area। এটি positive sample-কে negative sample-এর তুলনায় বেশি score দেওয়ার ranking ability বোঝাতে সাহায্য করে।

AUC 0.5 প্রায় random ranking-এর মতো; 1.0 perfect ranking। Imbalanced dataset-এ Precision-Recall curve-ও দেখা জরুরি।

## 12.8 Regression metrics

**কখন ব্যবহার করবেন:** Continuous target-এর prediction error পরিমাপ করতে ব্যবহার করুন। Metric বাছাই করবেন business cost, outlier sensitivity এবং error ব্যাখ্যার সুবিধা অনুযায়ী।


**Regression error কী?**

Regression-এ model একটি সংখ্যা predict করে। Actual value ও predicted value-এর পার্থক্য হলো error/residual। Metric এই error-গুলোকে একত্রে summary করে, যাতে model কতটা ভুল করছে তা বোঝা যায়।


ধরা যাক actual values: `[3, 5, 7]` এবং predictions: `[2, 5, 8]`

Errors:
- 3 - 2 = 1
- 5 - 5 = 0
- 7 - 8 = -1

### MAE

**কখন ব্যবহার করবেন:** গড় absolute error মূল target unit-এ বুঝতে চাইলে এবং বড় ভুলকে square করে অতিরিক্ত penalty দিতে না চাইলে ব্যবহার করুন।


`MAE = Σ|actual - predicted| / n`

এখানে absolute error নেওয়া হয়।

`MAE = (1 + 0 + 1) / 3 = 0.667`

সহজে original unit-এ error বোঝা যায়।

### MSE

**কখন ব্যবহার করবেন:** বড় error-কে ছোট error-এর তুলনায় বেশি penalty দিতে চাইলে এবং optimization-এ differentiable squared loss দরকার হলে ব্যবহার করুন। Outlier-এ খুব sensitive।


`MSE = Σ(actual - predicted)^2 / n`

`MSE = (1^2 + 0^2 + (-1)^2) / 3 = 2/3 = 0.667`

বড় error square হওয়ার কারণে বেশি penalty পায়। Unit-ও square হয়ে যায়।

### RMSE

**কখন ব্যবহার করবেন:** Squared-error penalty রাখতে চান, কিন্তু error-কে target-এর মূল unit-এ প্রকাশ করতে চান—এমন হলে ব্যবহার করুন। বড় error-এ sensitive।


`RMSE = sqrt(MSE)`

`RMSE = sqrt(0.667) ≈ 0.816`

Original target-এর unit-এ থাকে এবং বড় error-কে বেশি গুরুত্ব দেয়।

### R-squared

**কখন ব্যবহার করবেন:** Model target-এর variation-এর কত অংশ baseline mean model-এর তুলনায় explain করছে তা summary করতে ব্যবহার করুন। এটি error-এর unit নয়; negative-ও হতে পারে এবং একা model quality নির্ধারণ করে না।


`R_squared = 1 - (SS_res / SS_tot)`

এখানে:
- `SS_res` = Σ(actual - predicted)^2
- `SS_tot` = Σ(actual - actual_mean)^2

R-squared model mean-only baseline-এর তুলনায় কতটা variation explain করছে তার একটি পরিমাপ। এটি negative-ও হতে পারে এবং একা model quality বিচার করার জন্য যথেষ্ট নয়।

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)
```

---

# PART 13 — Imbalanced Data

যখন একটি class অন্য class-এর তুলনায় অনেক বেশি থাকে, তখন dataset imbalanced।

উদাহরণ:
- Class 0 = 950
- Class 1 = 50

Majority class predict করলেই accuracy 95% হতে পারে, কিন্তু minority class একটিও ধরা নাও পড়তে পারে।

সম্ভাব্য কৌশল:
- Stratified split
- Class weights
- Training data-তে oversampling
- Training data-তে undersampling
- SMOTE-এর মতো synthetic sampling (শুধু training fold-এর ভেতরে)
- Accuracy-এর পাশাপাশি precision, recall, F1, PR-AUC দেখা

**সতর্কতা:** Split করার আগে oversampling করবেন না। তা করলে একই বা কাছাকাছি sample train/test উভয় জায়গায় চলে যেতে পারে।

---

# PART 14 — Text, Date, Time-series এবং Grouped Data

## 14.1 Text — TF-IDF

**কখন ব্যবহার করবেন:** Document বা message-কে numerical feature-এ রূপান্তর করে traditional ML classifier-এ ব্যবহার করতে পারেন, যখন word/phrase frequency গুরুত্বপূর্ণ। Vocabulary ও IDF শুধু training text-এ fit করুন; semantics/context গভীরভাবে ধরতে TF-IDF যথেষ্ট নাও হতে পারে।


**TF-IDF কী?**

Text-এর প্রতিটি word-কে numerical weight দেওয়া হয়। কোনো word একটি document-এ বারবার থাকলে TF বাড়ে; কিন্তু word-টি সব document-এ থাকলে সেটি আলাদা করে চেনাতে কম সাহায্য করে, তাই IDF কমে। ফলে document-কে আলাদা করতে সাহায্যকারী তুলনামূলক বিরল word বেশি weight পেতে পারে।


TF-IDF text-কে numerical feature-এ রূপান্তর করে। কোনো document-এ একটি word কতটা গুরুত্বপূর্ণ তা তার local frequency এবং সব document-এ rarity দিয়ে বোঝায়।

**TF (Term Frequency):** একটি document-এ term কতবার এসেছে, সাধারণত document length দিয়ে normalize করা হয়।

একটি সহজ version:

`TF = document-এ term-এর count / document-এর মোট term count`

**IDF (Inverse Document Frequency):**

`IDF = log( total_documents / documents_containing_term )`

এখানে:
- `total_documents` = মোট document সংখ্যা
- `documents_containing_term` = যে document-গুলোতে term আছে

**TF-IDF:**

`TF-IDF = TF * IDF`

যে শব্দ অনেক document-এ আছে, তার IDF কম হতে পারে। কোনো নির্দিষ্ট document-এ গুরুত্বপূর্ণ কিন্তু সব document-এ বিরল word বেশি weight পেতে পারে।

```python
from sklearn.feature_extraction.text import TfidfVectorizer

texts = [
    "The service was excellent",
    "The delivery was late",
    "Excellent support and fast service"
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=100
)

text_features = vectorizer.fit_transform(texts)
```

**সতর্কতা:** Vectorizer training text-এ fit করুন; test text-এ শুধু transform করুন।

## 14.2 Date features

**কখন ব্যবহার করবেন:** Date/time থেকে weekday, month, hour, holiday, elapsed duration ইত্যাদি বের করুন যখন calendar pattern বা seasonality target-কে প্রভাবিত করে। Prediction-এর সময় যে date তথ্য জানা থাকবে শুধু সেটিই ব্যবহার করুন।


Year, month, day, weekday, hour, weekend indicator এবং event থেকে elapsed time বের করা যায়।

```python
df["signup_date"] = pd.to_datetime(df["signup_date"])
df["signup_month"] = df["signup_date"].dt.month
df["signup_weekday"] = df["signup_date"].dt.dayofweek
```

## 14.3 Time-series

**কখন ব্যবহার করবেন:** Observation সময়ক্রমে নির্ভরশীল হলে chronological validation, lag/rolling features এবং trend/seasonality analysis ব্যবহার করুন। Random split সাধারণত এড়িয়ে চলুন; future leakage পরীক্ষা করুন।


Time-series-এ chronological order বজায় রাখতে হবে।

- সময় অনুযায়ী sort করুন।
- Past দিয়ে future predict করুন।
- Chronological split করুন।
- Lag এবং rolling feature past information দিয়ে তৈরি করুন।
- Future data training-এ ঢুকতে দেবেন না।

## 14.4 Grouped data

**কখন ব্যবহার করবেন:** Data ব্যক্তি/customer/product/site অনুযায়ী clustered হলে group-level aggregation বা group split ব্যবহার করুন। একই group-এর information train/test-এ ভাগ হয়ে গেলে evaluation বাস্তবের চেয়ে ভালো দেখাতে পারে।


একই customer, patient, machine বা household-এর বহু row থাকলে group-aware split দরকার হতে পারে।

`GroupShuffleSplit` অথবা `GroupKFold` ব্যবহার করে একই group যেন train ও test উভয় জায়গায় না যায় তা নিশ্চিত করুন।

---

# PART 15 — কোন পরিস্থিতিতে কোন Technique?

| পরিস্থিতি | Technique বিবেচনা করুন |
|---|---|
| Dataset বুঝতে হবে | `head`, `info`, `describe`, `shape` |
| Numerical missing value | Mean/Median imputation |
| Categorical missing value | Mode/`Unknown` |
| Duplicate row | `duplicated`, `drop_duplicates` |
| Inconsistent text | `strip`, `lower`, `title` |
| Impossible value | Domain validation |
| Potential outlier | Histogram, boxplot, IQR, Z-score |
| Unordered category | One-Hot Encoding |
| Ordered category | Ordinal Encoding |
| Yes/No | Binary mapping |
| High-cardinality category | Frequency বা careful target encoding |
| Distance/gradient model | Scaling বিবেচনা |
| Tree-based model | Scaling সাধারণত জরুরি নয় |
| Strong right skew | Log transform বিবেচনা |
| Date/time | Calendar ও elapsed-time feature |
| Combined effect | Interaction feature |
| Numerical বনাম numerical | Pearson/Spearman |
| Categorical বনাম categorical | Chi-Square |
| Numerical outcome across groups | ANOVA বা উপযুক্ত alternative |
| Feature-target screening | Mutual Information |
| Linear model-এ correlated inputs | Correlation/VIF |
| Imbalanced target | Stratification, class weight, training-only resampling |
| Repeated entities | Group-based split |
| Time-dependent records | Chronological split |
| Repeatable preprocessing | Pipeline + ColumnTransformer |

---

# PART 16 — Reusable Project Checklist

প্রতিটি project-এ সব checkbox অন্ধভাবে tick করবেন না। আগে যাচাই করুন step-টি আপনার problem-এর জন্য দরকার কি না।

## A. Data বোঝা

- [ ] Problem type নির্ধারণ করেছি: classification, regression, clustering, forecasting ইত্যাদি।
- [ ] Supervised হলে target চিহ্নিত করেছি।
- [ ] Row, column, data type এবং sample record দেখেছি।
- [ ] Numerical summary ও category count দেখেছি।
- [ ] Target distribution দেখেছি।
- [ ] গুরুত্বপূর্ণ feature-এর distribution plot করেছি।
- [ ] Feature ও target-এর relationship explore করেছি।

## B. Data Cleaning

- [ ] Duplicate check করেছি।
- [ ] Missing count ও percentage দেখেছি।
- [ ] Invalid value এবং domain rule check করেছি।
- [ ] Category label standardize করেছি।
- [ ] Data type ঠিক করেছি।
- [ ] Missing value handling-এর কারণ লিখেছি।
- [ ] Outlier investigate করেছি; অন্ধভাবে delete করিনি।

## C. Feature Preparation

- [ ] X এবং y আলাদা করেছি।
- [ ] অপ্রয়োজনীয় ID বা leakage column বাদ দেওয়ার সিদ্ধান্ত নিয়েছি।
- [ ] দরকার হলে date, ratio, bin বা interaction feature তৈরি করেছি।
- [ ] Category অনুযায়ী encoding বেছে নিয়েছি।
- [ ] Model-এর প্রয়োজন হলে numerical feature scale করেছি।
- [ ] Skew থাকলে transformation বিবেচনা করেছি।
- [ ] Feature selection training data-এর মধ্যে করেছি।

## D. Split এবং Leakage Prevention

- [ ] Random, stratified, group-based বা time-based split সঠিকভাবে বেছে নিয়েছি।
- [ ] Preprocessing fit করার আগে test set আলাদা করেছি।
- [ ] Imputer training data-তে fit করেছি।
- [ ] Encoder training data-তে fit করেছি।
- [ ] Scaler training data-তে fit করেছি।
- [ ] Feature selection ও resampling training fold-এর মধ্যে রেখেছি।
- [ ] Pipeline ব্যবহার করেছি বা কেন করিনি তা লিখেছি।

## E. Train এবং Evaluate

- [ ] Simple baseline model তৈরি করেছি।
- [ ] Validation বা cross-validation দিয়ে model compare করেছি।
- [ ] Problem অনুযায়ী metric বেছে নিয়েছি।
- [ ] Overfitting ও underfitting পরীক্ষা করেছি।
- [ ] Held-out test set-এ final evaluation করেছি।
- [ ] Preprocessing decision এবং limitation document করেছি।
- [ ] Complete fitted pipeline save করেছি।

---

# PART 17 — Tabular ML Project-এর Recommended Order

1. Dataset load ও inspect করুন।
2. Target এবং prediction time-এ পাওয়া যায় এমন feature চিহ্নিত করুন।
3. Distribution ও target relationship explore করুন।
4. Duplicate, missing, invalid value এবং category consistency check করুন।
5. সঠিক split strategy নির্বাচন করুন।
6. Train/test split করুন।
7. Preprocessing pipeline তৈরি করুন:
   - Numerical: impute; দরকার হলে scale।
   - Categorical: impute; তারপর one-hot বা ordinal encode।
8. যুক্তিযুক্ত feature engineering যোগ করুন।
9. Baseline model train করুন।
10. Validation/cross-validation দিয়ে evaluate করুন।
11. Alternative compare ও tuning করুন।
12. Held-out test set-এ final evaluation করুন।
13. শুধু model নয়, complete fitted pipeline save করুন।

---

# PART 18 — গুরুত্বপূর্ণ Mathematical Symbols ও Terms

| Symbol / Term | সহজ অর্থ |
|---|---|
| `x` | একটি input value |
| `y` | Target বা output value |
| `n` | Sample-এর observation সংখ্যা |
| `N` | Population-এর observation সংখ্যা |
| `Σ` | সব নির্দিষ্ট term যোগ করা |
| `sqrt()` | Square root |
| `^2` | Square; value × value |
| `abs(x)` | Absolute value; sign বাদ দিয়ে magnitude |
| `mean` | গড় |
| `median` | সাজানো data-এর মাঝের মান |
| `SD` | Standard deviation |
| `Q1` | 25th percentile |
| `Q2` | Median বা 50th percentile |
| `Q3` | 75th percentile |
| `IQR` | Q3 - Q1 |
| `log()` | Logarithm |
| `ln()` | Natural logarithm |
| `p-value` | Null hypothesis ধরে observed বা আরও extreme result-এর probability |
| `R-squared` | Regression-এ explained variation-এর পরিমাপ |
| `TP` | True Positive |
| `TN` | True Negative |
| `FP` | False Positive |
| `FN` | False Negative |

---

# Final Principles

- **EDA আগে:** Data না বুঝে transformation শুরু করবেন না।
- **কারণ ছাড়া transformation নয়:** বেশি preprocessing মানেই ভালো model নয়।
- **Information সংরক্ষণ করুন:** Binning, row deletion এবং feature selection তথ্য হারাতে পারে।
- **Prediction moment বিবেচনা করুন:** Prediction-এর সময় feature-টি বাস্তবে পাওয়া যাবে কি না যাচাই করুন।
- **Leakage আটকান:** Data থেকে শেখা transformation training data-তে fit করুন।
- **সঠিক evaluation:** Problem অনুযায়ী split এবং metric নির্বাচন করুন।
- **Baseline রাখুন:** প্রতিটি নতুন step baseline-এর সঙ্গে compare করুন।
- **Decision document করুন:** কী পরিবর্তন করেছেন, কেন করেছেন এবং validation performance কীভাবে বদলেছে লিখুন।

> **Model-ready data মানে এমন data নয় যেখানে সব ধরনের transformation প্রয়োগ করা হয়েছে। Model-ready data হলো এমন data, যেটিকে সঠিকভাবে বোঝা, পরিষ্কার, represent, split এবং নির্দিষ্ট prediction task-এর জন্য প্রস্তুত করা হয়েছে।**