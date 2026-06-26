"""Finding which category has the most turnover"""

import pandas as pd
import os
import sqlite3


def create_sum_category(conn):
    # creating the pandas dataframe from the database
    highbrow = pd.read_sql("SELECT * FROM highbrow", conn)

    cat_sums = highbrow.filter(like="cat").sum().reset_index().round(2)

    # 2. Rename columns to match your requirements
    cat_sums.columns = ["id", "sum"]

    cat_sums.to_sql("category_sum", conn, if_exists="replace", index=False)
    return 


# HOUSEHOLDTYPOLOGY
def learn_house_hold_topology(conn):
    highbrow = pd.read_sql("SELECT * FROM highbrow", conn)

    return highbrow['HOUSEHOLDTYPOLOGY'].unique().tolist()

# verify rev_ticket
def verify_rev_ticket(conn):
    df = pd.read_sql("SELECT * FROM highbrow", conn)
    is_correct = df.filter(regex='^cat').sum(axis=1)
    print(f"Are all sums correct? {is_correct}")

def calculate_01(conn):
    df = pd.read_sql("SELECT * FROM highbrow", conn)
    counts_list = df['bought_highbrow_wines'].value_counts().reindex([0, 1], fill_value=0).tolist()
    print(counts_list)  # Output example: [45, 12]

# finding skewed columns 
def skew_col(conn):
    df = pd.read_sql("SELECT * FROM highbrow", conn)
    # Calculate skewness for all numeric columns
    skew_values = df.select_dtypes(include='number').skew()

    # Filter columns with high skewness (typically > 1 or < -1)
    high_skew = skew_values[skew_values.abs() > 1]
    print(high_skew)


# create 2 different dataframes and saving it in separated database
def split_data(df):
    code_dir = os.path.dirname(__file__)
    db_path = os.path.join(code_dir, "..", "data", "data_sep.db")

    conn = sqlite3.connect(db_path)

    df_0 = df[df['bought_highbrow_wines'] == 0]
    df_1 = df[df['bought_highbrow_wines'] == 1]

    df_0.to_sql("zeros", conn, if_exists="replace", index=False)
    df_1.to_sql("ones", conn, if_exists="replace", index=False)
    conn.close()



if __name__ == "__main__":
    code_dir = os.path.dirname(__file__)
    db_path = os.path.join(code_dir, "..", "data", "data_2016_new.db")

    conn = sqlite3.connect(db_path)
    print("Connected to database")

    df = pd.read_sql("SELECT * FROM highbrow", conn)

    print(__file__)

    conn.close()

