#!/bin/bash
# Exclude both merged_file.csv and filtered_file.csv from the glob: on the second run both already exist
# and including them would duplicate the data in the output.
ls -1 *.csv | grep -v -e merged_file -e filtered_file | head -n 1 | xargs head -n 1 > merged_file.csv
ls -1 *.csv | grep -v -e merged_file -e filtered_file | xargs tail -q -n +2 | tee -a merged_file.csv | wc -l

head -n 1 merged_file.csv > filtered_file.csv
tail -n +2 merged_file.csv | awk -F',' '$1 != "<IP_LAN_2>" && $1 != "<IP_LAN_1>" && $1 != "<IP_LAN_4>" && $1 != "<IP_LAN_3>" && $2 != "<IP_LAN_3>" && $2 != "<IP_LAN_2>" && $2 != "<IP_LAN_1>" && $2 != "<IP_LAN_4>"' | tee -a filtered_file.csv | wc -l
