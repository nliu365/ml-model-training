#!/usr/bin/env python3
"""
Script to load Books_Data_Clean.csv into MotherDuck in batches
"""

import pandas as pd
import csv

def load_books_data_batch():
    # Read the CSV file
    print("Reading Books_Data_Clean.csv...")
    df = pd.read_csv('Books_Data_Clean.csv')
    
    print(f"Loaded {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    
    # Display basic info
    print("\nDataset Info:")
    print(df.info())
    
    # Display basic statistics
    print("\nBasic Statistics:")
    print(df.describe())
    
    # Prepare data for SQL insertion
    print("\nPreparing data for SQL insertion...")
    
    # Create SQL INSERT statements
    sql_statements = []
    
    for _, row in df.iterrows():
        # Handle missing values and escape single quotes
        book_name = str(row['Book Name']).replace("'", "''") if pd.notna(row['Book Name']) else 'NULL'
        author = str(row['Author']).replace("'", "''") if pd.notna(row['Author']) else 'NULL'
        language_code = str(row['language_code']).replace("'", "''") if pd.notna(row['language_code']) else 'NULL'
        author_rating = str(row['Author_Rating']).replace("'", "''") if pd.notna(row['Author_Rating']) else 'NULL'
        genre = str(row['genre']).replace("'", "''") if pd.notna(row['genre']) else 'NULL'
        publisher = str(row['Publisher ']).replace("'", "''") if pd.notna(row['Publisher ']) else 'NULL'
        
        # Handle numeric values
        publishing_year = row['Publishing Year'] if pd.notna(row['Publishing Year']) else 'NULL'
        book_average_rating = row['Book_average_rating'] if pd.notna(row['Book_average_rating']) else 'NULL'
        book_ratings_count = int(row['Book_ratings_count']) if pd.notna(row['Book_ratings_count']) else 'NULL'
        gross_sales = row['gross sales'] if pd.notna(row['gross sales']) else 'NULL'
        publisher_revenue = row['publisher revenue'] if pd.notna(row['publisher revenue']) else 'NULL'
        sale_price = row['sale price'] if pd.notna(row['sale price']) else 'NULL'
        sales_rank = int(row['sales rank']) if pd.notna(row['sales rank']) else 'NULL'
        units_sold = int(row['units sold']) if pd.notna(row['units sold']) else 'NULL'
        index_val = int(row['index']) if pd.notna(row['index']) else 'NULL'
        
        sql = f"""INSERT INTO books_data VALUES (
            {index_val},
            {publishing_year},
            '{book_name}',
            '{author}',
            '{language_code}',
            '{author_rating}',
            {book_average_rating},
            {book_ratings_count},
            '{genre}',
            {gross_sales},
            {publisher_revenue},
            {sale_price},
            {sales_rank},
            '{publisher}',
            {units_sold}
        );"""
        
        sql_statements.append(sql)
    
    # Write SQL statements to file
    with open('books_data_insert.sql', 'w') as f:
        f.write("-- Books Data Insert Statements\n")
        f.write("-- Generated from Books_Data_Clean.csv\n\n")
        for sql in sql_statements:
            f.write(sql + '\n')
    
    print(f"Generated {len(sql_statements)} SQL INSERT statements")
    print("SQL statements written to books_data_insert.sql")
    
    # Also create a summary file
    with open('books_data_summary.txt', 'w') as f:
        f.write("Books Data Summary\n")
        f.write("==================\n\n")
        f.write(f"Total Records: {len(df)}\n")
        f.write(f"Columns: {list(df.columns)}\n\n")
        f.write("Data Types:\n")
        f.write(str(df.dtypes) + "\n\n")
        f.write("Basic Statistics:\n")
        f.write(str(df.describe()) + "\n\n")
        f.write("Missing Values:\n")
        f.write(str(df.isnull().sum()) + "\n\n")
        f.write("Sample Data (first 10 rows):\n")
        f.write(str(df.head(10)) + "\n")
    
    print("Summary written to books_data_summary.txt")

if __name__ == "__main__":
    load_books_data_batch()
