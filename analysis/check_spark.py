import pandas as pd

#file with details of the race
file = pd.read_csv("/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv")
race_cols = ["race_asian", "race_african_amer" , "race_native_amer" , "race_native_hawaiian", "race_white", "race_other" , "hispanic" , "race_more_than_one_calc" ]

print(file['hispanic'].value_counts())

# for col, col_data  in file.items():
#     if col in race_cols:
#         total = col_data.sum()
#         print(f"{col} has {total} in the entire dataset")
