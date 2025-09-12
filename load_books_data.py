#!/usr/bin/env python3
"""
Script to load Books_Data_Clean.csv into MotherDuck
"""

import pandas as pd
import duckdb

def load_books_data():
    # Read the CSV file
    print("Reading Books_Data_Clean.csv...")
    df = pd.read_csv('Books_Data_Clean.csv')
    
    print(f"Loaded {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    
    # Display basic info
    print("\nDataset Info:")
    print(df.info())
    
    # Display first few rows
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Display basic statistics
    print("\nBasic Statistics:")
    print(df.describe())
    
    # Connect to MotherDuck and create table
    print("\nConnecting to MotherDuck...")
    conn = duckdb.connect('md:books_analysis')
    
    # Drop existing table if it exists
    conn.execute("DROP TABLE IF EXISTS books_data")
    
    # Create table with proper schema
    create_table_sql = """
    CREATE TABLE books_data (
        index INTEGER,
        publishing_year DOUBLE,
        book_name VARCHAR,
        author VARCHAR,
        language_code VARCHAR,
        author_rating VARCHAR,
        book_average_rating DOUBLE,
        book_ratings_count INTEGER,
        genre VARCHAR,
        gross_sales DOUBLE,
        publisher_revenue DOUBLE,
        sale_price DOUBLE,
        sales_rank INTEGER,
        publisher VARCHAR,
        units_sold INTEGER
    )
    """
    
    conn.execute(create_table_sql)
    print("Table created successfully")
    
    # Insert data in batches
    print("Inserting data...")
    batch_size = 100
    
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size]
        
        # Prepare data for insertion
        data_tuples = []
        for _, row in batch.iterrows():
            data_tuple = (
                int(row['index']) if pd.notna(row['index']) else None,
                float(row['Publishing Year']) if pd.notna(row['Publishing Year']) else None,
                str(row['Book Name']) if pd.notna(row['Book Name']) else None,
                str(row['Author']) if pd.notna(row['Author']) else None,
                str(row['language_code']) if pd.notna(row['language_code']) else None,
                str(row['Author_Rating']) if pd.notna(row['Author_Rating']) else None,
                float(row['Book_average_rating']) if pd.notna(row['Book_average_rating']) else None,
                int(row['Book_ratings_count']) if pd.notna(row['Book_ratings_count']) else None,
                str(row['genre']) if pd.notna(row['genre']) else None,
                float(row['gross sales']) if pd.notna(row['gross sales']) else None,
                float(row['publisher revenue']) if pd.notna(row['publisher revenue']) else None,
                float(row['sale price']) if pd.notna(row['sale price']) else None,
                int(row['sales rank']) if pd.notna(row['sales rank']) else None,
                str(row['Publisher ']) if pd.notna(row['Publisher ']) else None,
                int(row['units sold']) if pd.notna(row['units sold']) else None
            )
            data_tuples.append(data_tuple)
        
        # Insert batch
        conn.executemany("""
            INSERT INTO books_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, data_tuples)
        
        print(f"Inserted batch {i//batch_size + 1}/{(len(df)-1)//batch_size + 1}")
    
    # Verify the data
    result = conn.execute("SELECT COUNT(*) FROM books_data").fetchone()
    print(f"\nTotal records in MotherDuck: {result[0]}")
    
    # Close connection
    conn.close()
    print("Data loading completed successfully!")

if __name__ == "__main__":
    load_books_data()
