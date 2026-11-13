# 新工件互斥模型下七算法正式实验

共184条记录：CDR2/3/4各8条，CP-SAT、GA、VNS、KG-ALNS B2各40条。全部记录通过独立验证和资格预算检查。

## 平均结果

|算法|平均Cmax|平均恢复资格数|平均搜索/构造时间(s)|
|---|---:|---:|---:|
|CDR2|111.750|2.875|0.020|
|CDR3|64.250|3.000|0.034|
|CDR4|54.000|2.875|0.064|
|CP-SAT|49.000|2.800|172.089|
|GA|58.475|2.950|180.769|
|VNS|57.725|2.850|180.154|
|KG-ALNS-B2|47.750|2.600|180.035|

验收文件：`FORMAL_EXPERIMENT_COMPLETED.json`。KG-ALNS B2逐迭代Trace共40份，算子和掩码统计见`kg_alns_mechanism_statistics.csv`。

KG-ALNS B2相对CP-SAT/GA/VNS的字典序配对统计见`paired_statistics.csv`。
