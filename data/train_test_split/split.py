import random
import os
import sys
from tqdm import tqdm

def split_large_file_stream(input_filepath, train_ratio=0.98, val_ratio=0.01):
    if not os.path.exists(input_filepath):
        print(f"Error: Input file '{input_filepath}' not found.")
        return
    
    base_name, _ = os.path.splitext(os.path.basename(input_filepath))
    output_dir = os.path.dirname(input_filepath)

    train_filepath = os.path.join(output_dir, f"{base_name}_train.txt")
    validation_filepath = os.path.join(output_dir, f"{base_name}_validation.txt")
    test_filepath = os.path.join(output_dir, f"{base_name}_test.txt")

    total_lines = 0
    train_count = 0
    val_count = 0
    test_count = 0

    print(f"Processing '{input_filepath}' in streaming mode...")

    try:
        # Open all three output files for writing at the same time
        with open(input_filepath, 'r', encoding='utf-8') as infile, \
             open(train_filepath, 'w', encoding='utf-8') as train_file, \
             open(validation_filepath, 'w', encoding='utf-8') as val_file, \
             open(test_filepath, 'w', encoding='utf-8') as test_file:

            for line in tqdm(infile, desc="Processing lines"):
                total_lines += 1
                rand_val = random.random()

                # Decide which file to write the line to based on the ratios
                if rand_val < train_ratio:
                    train_file.write(line)
                    train_count += 1
                elif rand_val < train_ratio + val_ratio:
                    val_file.write(line)
                    val_count += 1
                else:
                    test_file.write(line)
                    test_count += 1

    except IOError as e:
        print(f"An I/O error occurred: {e}")
        return
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return

    print("\n--- Splitting Summary ---")
    print(f"Total lines processed: {total_lines}")
    print(f"Training set:   {train_count:>8} lines written to '{train_filepath}'")
    print(f"Validation set: {val_count:>8} lines written to '{validation_filepath}'")
    print(f"Test set:       {test_count:>8} lines written to '{test_filepath}'")
    print("-------------------------\n")


if len(sys.argv) != 2:
    print("\nUsage: python split_script.py <input_file>")
    print("Example: python split_script.py data/en_raw.txt\n")
    sys.exit(1)

input_file = sys.argv[1]

split_large_file_stream(input_file)
