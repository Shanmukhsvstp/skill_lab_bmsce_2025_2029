"""
EXP1: , comment, spam (classified as 1 if spam, 0 if not)
"""

import pandas as pd

ds1 = pd.read_csv("ds1.csv")
ds2 = pd.read_csv("ds2.csv")

test = pd.read_csv("ds2.csv")

ds_comment_spam_class_array = []

# MAIN:
# for i, each in ds1.iterrows():
#     ds_comment_spam_class_array.append({"comment": each["comment_text"], "spam": each["label_spam"]})

# for i, each in ds2.iterrows():
#     ds_comment_spam_class_array.append({"comment": each["CONTENT"], "spam": each["CLASS"]})


# TEST:

for i, each in test.iterrows():
    ds_comment_spam_class_array.append({"comment": each["CONTENT"], "spam": each["CLASS"]})


ds_comment_spam_class = pd.DataFrame(ds_comment_spam_class_array)

ds_comment_spam_class.to_csv("exp1_test.csv")