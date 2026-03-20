#!/usr/bin/env python
# coding: utf-8

# Dependencies
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from typing import Dict
import matplotlib.pyplot as plt

# Importing dataset into a pandas dataframe
dataframe = pd.read_csv("Sales_Data.csv")

# Dropping duplicate rows
dataframe.drop_duplicates(inplace=True)

# Dropping rows with null values for the CustomerNo feature
dataframe.dropna(inplace=True)
dataframe.reset_index(drop=True, inplace=True)

# Casting data in the Date column into datetime type
dataframe["Date"] = pd.to_datetime(dataframe["Date"])

# Adding the following features as columns in the dataframe
dataframe["Day"] = dataframe["Date"].dt.day
dataframe["Month"] = dataframe["Date"].dt.month
dataframe["Year"] = dataframe["Date"].dt.year
dataframe["Day_name"] = dataframe["Date"].dt.day_name()

# Filtering out the data from December 2018, we will focus only on 2019 data forward
dataframe = dataframe[dataframe["Year"]==2019]

# Filtering out cancelled transactions, we will focus only on valid purchases forward
dataframe = dataframe.drop(dataframe[dataframe["Quantity"]<0].index)

# Renaming the columns in the dataframe
dataframe.rename(columns={
"TransactionNo":"Transaction_id",
"ProductName":"Product_name",
"ProductNo":"Product_id",
"CustomerNo":"Customer_id"}, inplace=True)

# Adding the profit feature as columns in the dataframe
dataframe["Profit"] = dataframe["Price"]*dataframe["Quantity"]

# Transaction utilities
transaction_revenues = dataframe.groupby(by=["Transaction_id"])["Profit"].sum(numeric_only=True).reset_index(name="Revenue")

# Calculate the z-score for each transaction utility
z_score = np.abs(stats.zscore(transaction_revenues["Revenue"]))
threshold = 1
outliers = transaction_revenues[z_score>threshold]

# Dropping the outlier transaction utilities
transaction_revenues = transaction_revenues.drop(outliers.index)
for outlier_transaction_id in outliers['Transaction_id']:
    dataframe = dataframe.drop(dataframe[dataframe["Transaction_id"]==outlier_transaction_id].index)

min_transaction_utility = round(transaction_revenues["Revenue"].min(), 2)
mean_transaction_utility = round(transaction_revenues["Revenue"].mean(), 2)
max_transaction_utility = round(transaction_revenues["Revenue"].max(), 2)
median_transaction_utility = round(transaction_revenues["Revenue"].median(), 2)
standard_deviation = round(transaction_revenues["Revenue"].std(), 2)
print("Minimum transaction utility:", min_transaction_utility)
print("Mean transaction utility:", mean_transaction_utility)
print("Maximum transaction utility:", max_transaction_utility)
print("Median transaction utility:", median_transaction_utility)
print("Standard Deviation:", standard_deviation)

# Monthly revenue distribution
montlhy_revenue = dataframe.groupby(by=["Month"])["Profit"].sum(numeric_only=True).reset_index(name="Revenue")
'''plt.figure(figsize=[16,5])
sns.barplot(data=montlhy_revenue, x=montlhy_revenue.index+1, y=montlhy_revenue["Revenue"], color="steelblue")
plt.title("Distribution of monthly revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid(alpha=0.35)
plt.show()'''

# Transaction count
def parse_transaction(dataframe):
    transaction_count = dataframe['Transaction_id'].nunique()
    transactions = dataframe['Transaction_id'].unique()
    print(f"Total transactions: {transaction_count}")
    return transactions

# Product count
def parse_product(dataframe, transactions):
    transaction_dataframe = dataframe.groupby(['Transaction_id','Product_id']).sum(numeric_only=True)
    products = []
    for key, value in transaction_dataframe.iterrows():
        if key[0] in transactions:
            if key[1] not in products:
                products.append(key[1])    
    print(f"There are {len(products)} unique products in the dataframe.")
    products = np.array(products)
    return products

# Mean transaction utility
def mean_transaction_utility(dataframe, transactions):
    transaction_revenues = dataframe.groupby(by=['Transaction_id'])['Profit'].sum(numeric_only=True).reset_index(name='Revenue')
    revenues = []
    transactions_id = [item['Transaction_id'] for index, item in transaction_revenues.iterrows()]
    for transaction_id in transactions:
        if transaction_id in transactions_id:
            revenue_index = np.where(transaction_revenues['Transaction_id']==transaction_id)[0][0]
            revenue = transaction_revenues.loc[revenue_index]['Revenue']
            revenues.append(revenue)
    revenues = pd.DataFrame(revenues, columns=['Revenue'])
    mean_transaction_utility = revenues["Revenue"].mean()
    mean_transaction_utility = round(mean_transaction_utility, 2)
    print("Minimum utility:", mean_transaction_utility)
    return mean_transaction_utility

# Monthly dataframe extraction
def monthly_dataframe(dataframe, month):
    dataframe = dataframe[dataframe["Month"]==month]
    return dataframe

# Item class
class Item:
    def __init__(self, item_id, transaction_weighted_utility, support_count):
        self.item_id = item_id
        self.transaction_weighted_utility = transaction_weighted_utility
        self.support_count = support_count
        
# Utility list class
class UtilityList:
    def __init__(self, item_utility, remaining_utility):
        self.item_utility = item_utility
        self.remaining_utility = remaining_utility
        
# Item's utility list class
class ItemUtilityList:
    def __init__(self, item_id, utilities_list=Dict[str, UtilityList]):
        self.item_id = item_id
        self.utilities_list = utilities_list
        
# High utility itemset class
class HighUtilityItemset:
    def __init__(self, itemset_id, itemset_utility):
        self.itemset_id = itemset_id
        self.itemset_utility = itemset_utility

# Transaction database extraction
def extract_transaction_database(dataframe, transactions, products):
    transactionwise_dataframe = dataframe.groupby(['Transaction_id','Product_id']).sum(numeric_only=True)
    rows, columns = (transactions.size, products.size)
    transaction_database = [[0 for i in range(columns)] for j in range(rows)]    
    for key, value in transactionwise_dataframe.iterrows():
        if key[0] in transactions:
            row = np.where(transactions==key[0])[0][0]
            if key[1] in products:
                column = np.where(products==key[1])[0][0]
                transaction_database[row][column] = round(value.Profit, 2)
    return transaction_database

# Transaction utilities
def fetch_transaction_utilities(dataframe):
    transaction_utilities = dataframe.groupby(by=["Transaction_id"])["Profit"].sum(numeric_only=True)
    transaction_utilities = [round(transaction_utility, 2) for transaction_utility in transaction_utilities]
    return transaction_utilities

# Items transaction weighted utility & support count
def extract_item_gravity(transaction_database, products, transaction_utilities):
    item_gravities = []
    for item_counter in enumerate(products):
        transaction_weighted_utility = 0
        support_count = 0
        item_id = item_counter[1]
        for transaction_counter in enumerate(transaction_database):
            item_no = item_counter[0]
            transaction_no = transaction_counter[0]
            utilities = transaction_counter[1]
            item_utility = utilities[item_no]
            if item_utility != 0:
                transaction_weighted_utility += transaction_utilities[transaction_no]
                support_count += 1
        item = Item(item_id, transaction_weighted_utility, support_count)
        item_gravities.append(item)
    return item_gravities

# Promising items identification
def identify_revised_items(items, item_gravities, item_minimum_transaction_weighted_utility):

    # Rearrange revised items as support count ascending order
    def merge_items(arr, left_index, mid_index, right_index):
        n1 = mid_index-left_index+1
        n2 = right_index-mid_index
        # Temporary arrays
        Left = [0]*(n1)
        Right = [0]*(n2)
        # Copy data to temporary arrays Left[] and Right[]
        for i in range(n1):
            Left[i] = arr[left_index+i]
        for i in range(n2):
            Right[i] = arr[mid_index+1+i]
        # Merge the temporary arrays back into arr[l..r]
        i = 0              # Initial index of first subarray
        j = 0              # Initial index of second subarray
        k = left_index     # Initial index of merged subarray
        while i<n1 and j<n2:
            left_item = Left[i]
            right_item = Right[j]
            if left_item.support_count < right_item.support_count:
                arr[k] = left_item
                i += 1
            elif left_item.support_count == right_item.support_count:
                if left_item.transaction_weighted_utility <= right_item.transaction_weighted_utility:
                    arr[k] = left_item
                    i += 1
                else:
                    arr[k] = right_item            
                    j += 1
            else:
                arr[k] = right_item
                j += 1
            k += 1   
        # Copy the remaining elements of Left[], if there are any
        while i < n1:
            arr[k] = Left[i]
            i += 1
            k += 1
        # Copy the remaining elements of Right[], if there are any
        while j < n2:
            arr[k] = Right[j]
            j += 1
            k += 1
    def merge_sort_items(arr, left_index, right_index):
        if left_index < right_index:
            mid_index = left_index+(right_index-left_index)//2
            merge_sort_items(arr, left_index, mid_index)
            merge_sort_items(arr, mid_index+1, right_index)
            merge_items(arr, left_index, mid_index, right_index)
    
    revised_items = []
    for counter in enumerate(items):
        item_index = counter[0]
        item_id = counter[1]
        for item_gravity in item_gravities:
            if item_gravity.item_id == item_id:
                item_transaction_weighted_utility = item_gravity.transaction_weighted_utility
                item_support_count = item_gravity.support_count
                if item_transaction_weighted_utility >= item_minimum_transaction_weighted_utility:
                    revised_item = Item(item_id, item_transaction_weighted_utility, item_support_count)
                    revised_items.append(revised_item)
                break                
    merge_sort_items(revised_items, 0, len(revised_items)-1)
    return revised_items

# Revised transaction database extraction
def extract_revised_transaction_database(dataframe, transactions, products, revised_items):
    revised_items_id = [revised_item.item_id for revised_item in revised_items]
    unpromised_items_id = [item_id for item_id in products if item_id not in revised_items_id]
    for unpromised_item_id in unpromised_items_id:
        dataframe = dataframe.drop(dataframe[dataframe["Product_id"]==unpromised_item_id].index)
    transaction_dataframe = dataframe.groupby(["Transaction_id","Product_id"]).sum(numeric_only=True)
    rows, columns = (transactions.size, len(revised_items))
    revised_transaction_database = [[0 for i in range(columns)] for j in range(rows)]    
    for key, value in transaction_dataframe.iterrows():
        if key[0] in transactions:
            row = np.where(transactions==key[0])[0][0]
            if key[1] in revised_items_id:
                column = revised_items_id.index(key[1])
                revised_transaction_database[row][column] = round(value.Profit, 2)
    
    revised_transaction_database = np.array(revised_transaction_database)
    revised_transaction_database = pd.DataFrame(revised_transaction_database, index=transactions, columns=revised_items_id)
    return revised_transaction_database

# Item's initial utility list construction
def generate_item_utilities_list(revised_transaction_database):
    revised_transactions_id = list(revised_transaction_database.index)
    revised_items_id = list(revised_transaction_database.columns)
    item_utilities_list = []
    for revised_item_id_counter in enumerate(revised_items_id):
        revised_item_id_index = revised_item_id_counter[0]
        revised_item_id = revised_item_id_counter[1]
        utilities_list = {}
        for revised_transaction_id_counter in enumerate(revised_transactions_id):
            revised_transaction_id_index = revised_transaction_id_counter[0]
            revised_transaction_id = revised_transaction_id_counter[1]
            revised_item_utility = revised_transaction_database.at[revised_transaction_id, revised_item_id]
            if revised_item_utility != 0:
                start = revised_item_id_index+1
                end = len(revised_items)
                remaining_utilities = revised_transaction_database.iloc[revised_transaction_id_index, start:end]
                remaining_utilities = list(remaining_utilities)
                remaining_utility = sum(remaining_utilities)
                utility_list = UtilityList(revised_item_utility, remaining_utility)
                utilities_list[revised_transaction_id] = utility_list
        item_utilities_list.append(ItemUtilityList(revised_item_id, utilities_list))
    return item_utilities_list

# Itemset id shortening
def shorten(string):
    string = str(string)
    string = string.split("+")
    string = set(string)
    string = str(string)
    string = string.replace("\', \'", "+")
    string = string.strip("{}'")
    return string

# Itemsets joining
def join(previous_item_utility_list=Dict[str, UtilityList], current_item_utility_list=Dict[str, UtilityList], next_item_utility_list=Dict[str, UtilityList]):
    itemset_utilities_list = {}
    for current_item_transaction_id in current_item_utility_list:
        current_item_utility = current_item_utility_list[current_item_transaction_id].item_utility
        try:
            next_item_transaction_id = current_item_transaction_id
            next_item_utility = next_item_utility_list[next_item_transaction_id].item_utility
            next_item_remaining_utility = next_item_utility_list[next_item_transaction_id].remaining_utility
            if previous_item_utility_list != None:
                try:
                    previous_item_transaction_id = current_item_transaction_id
                    previous_item_utility = previous_item_utility_list[previous_item_transaction_id].item_utility           
                    itemset_utility_list = UtilityList(current_item_utility+next_item_utility-previous_item_utility, next_item_remaining_utility)
                    itemset_utilities_list[current_item_transaction_id] = itemset_utility_list                
                except KeyError:
                    continue
            else:
                itemset_utility_list = UtilityList(current_item_utility+next_item_utility, next_item_remaining_utility)
                itemset_utilities_list[current_item_transaction_id] = itemset_utility_list
        except KeyError:
            continue
    return itemset_utilities_list

# High utility itemsets mining
def static_vars(**kwargs):
    def decorate(function):
        for k in kwargs:
            setattr(function, k, kwargs[k])
        return function
    return decorate
@static_vars(high_utility_itemsets=[])
def mining(predecessor_item, item_utilities_list, minimum_utility):
    for item_utility_counter in enumerate(item_utilities_list):
        current_item_index = item_utility_counter[0]
        current_item = item_utility_counter[1]
        current_item_utility = 0
        current_item_remaining_utility = 0
        for current_item_transaction_id in current_item.utilities_list:            
            current_item_utility += current_item.utilities_list[current_item_transaction_id].item_utility
            current_item_remaining_utility += current_item.utilities_list[current_item_transaction_id].remaining_utility
        if current_item_utility >= minimum_utility:
            high_utility_itemset = HighUtilityItemset(current_item.item_id, round(current_item_utility, 2))
            mining.high_utility_itemsets = mining.high_utility_itemsets+[high_utility_itemset]
        if current_item_utility+current_item_remaining_utility >= minimum_utility:
            itemset_utilities_list = []
            successor_item_index = current_item_index+1
            while successor_item_index < len(item_utilities_list):
                successor_item = item_utilities_list[successor_item_index]
                if predecessor_item != None:
                    itemset_utility_list = join(predecessor_item.utilities_list, current_item.utilities_list, successor_item.utilities_list)
                    itemset_id = f"{predecessor_item.item_id}+{current_item.item_id}+{successor_item.item_id}"
                else:
                    itemset_utility_list = join(None, current_item.utilities_list, successor_item.utilities_list)
                    itemset_id = f"{current_item.item_id}+{successor_item.item_id}"
                itemset_id = shorten(itemset_id)
                itemset_utilities_list = itemset_utilities_list+[ItemUtilityList(itemset_id, itemset_utility_list)]
                successor_item_index += 1
            mining(current_item, itemset_utilities_list, minimum_utility)
    return mining.high_utility_itemsets

# Store contents in a file
def store(file_name, mode, contents):
    with open(file_name, mode) as file:
        for line in contents:
            file.write(f"{line}\n")
        file.close()

# Select dataset by month
df = monthly_dataframe(dataframe, 1)
df = dataframe

# Limit the transaction
transactions = parse_transaction(df)
transactions = np.sort(transactions)
products = parse_product(df, transactions)
products = products[:70]
#minimum_utility = mean_transaction_utility(df, transactions)
minimum_utility = 2500

# Extracting transaction database
transaction_database = extract_transaction_database(df, transactions, products)

# Fetching transaction utilities
transaction_utilities = fetch_transaction_utilities(df)

# Calculating transaction weighted utility & support count
item_gravities = extract_item_gravity(transaction_database, products, transaction_utilities)

# Identifying promised items and sorting based on support count ascending order
revised_items = identify_revised_items(products, item_gravities, minimum_utility)

# Extracting revised transaction database
revised_transaction_database = extract_revised_transaction_database(df, transactions, products, revised_items)

# Storing revised transaction database
store("revised_transaction_database.txt", "w", revised_transaction_database.values.tolist())

# Constructing item's initial utility list
item_utilities_list = generate_item_utilities_list(revised_transaction_database)

# Exploring high utility itemsets
import time
def current_milli_time():
    return round(time.time() * 1000)
start = current_milli_time()
high_utility_itemsets = mining(None, item_utilities_list, minimum_utility)
mining.high_utility_itemsets = []
stop = current_milli_time()
high_utility_itemsets = sorted(high_utility_itemsets, key=lambda x: x.itemset_utility, reverse=False)
for high_utility_itemset in high_utility_itemsets:
    print(high_utility_itemset.itemset_id)
    print(high_utility_itemset.itemset_utility)
print("Runtime:", stop-start)

# Manually free up memory
import gc
del dataframe
del df
del transaction_revenues
del mean_transaction_utility
del median_transaction_utility
del standard_deviation
del z_score
del threshold
del outliers
del montlhy_revenue
del transactions
del products
del minimum_utility
del transaction_database
del transaction_utilities
del item_gravities
del revised_items
del revised_transaction_database
del item_utilities_list
del start
del stop
del high_utility_itemsets
gc.collect()

