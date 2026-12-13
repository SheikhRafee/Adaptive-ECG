# EXP01 summary: baseline model

- Date: 2026-12-11T13:32:16
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- Training time: 18.6 min (40 epochs, seed 0)
- Train / validation records: 17111 / 2156 (folds 1-8 / fold 9; fold 10 not used)

## Fold 9 AUROC

| lead set | macro_auroc | std | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| All 8 leads | 0.926 |  | 0.946 | 0.928 | 0.929 | 0.932 | 0.893 |
| Limb only (I+II) | 0.883 |  | 0.928 | 0.878 | 0.905 | 0.898 | 0.804 |
| Chest only (V1-V6) | 0.906 |  | 0.930 | 0.879 | 0.924 | 0.910 | 0.887 |
| Only I | 0.829 |  | 0.886 | 0.808 | 0.867 | 0.809 | 0.777 |
| Only II | 0.846 |  | 0.902 | 0.823 | 0.870 | 0.874 | 0.760 |
| Only V1 | 0.813 |  | 0.853 | 0.810 | 0.757 | 0.854 | 0.792 |
| Only V2 | 0.806 |  | 0.860 | 0.830 | 0.783 | 0.823 | 0.732 |
| Only V3 | 0.814 |  | 0.873 | 0.832 | 0.827 | 0.798 | 0.737 |
| Only V4 | 0.844 |  | 0.896 | 0.818 | 0.886 | 0.816 | 0.804 |
| Only V5 | 0.873 |  | 0.914 | 0.824 | 0.913 | 0.854 | 0.858 |
| Only V6 | 0.871 |  | 0.911 | 0.819 | 0.906 | 0.876 | 0.843 |
| Random 1 leads | 0.838 | 0.001 | 0.885 | 0.819 | 0.853 | 0.833 | 0.799 |
| Random 2 leads | 0.878 | 0.002 | 0.916 | 0.853 | 0.901 | 0.877 | 0.843 |
| Random 3 leads | 0.893 | 0.002 | 0.926 | 0.874 | 0.913 | 0.896 | 0.854 |
| Random 4 leads | 0.905 | 0.001 | 0.933 | 0.889 | 0.920 | 0.913 | 0.872 |
| Random 5 leads | 0.911 | 0.001 | 0.936 | 0.902 | 0.924 | 0.915 | 0.879 |
| Random 6 leads | 0.919 | 0.001 | 0.941 | 0.915 | 0.926 | 0.924 | 0.889 |
| Random 7 leads | 0.922 | 0.000 | 0.943 | 0.920 | 0.928 | 0.930 | 0.892 |
| Random 8 leads | 0.926 | 0.000 | 0.946 | 0.928 | 0.929 | 0.932 | 0.893 |

## What the numbers show

- With all 8 leads the model reaches a macro AUROC of 0.926 on fold 9.
- AUROC rises from 0.838 with 1 random lead to 0.926 with all 8.
- Chest leads alone give 0.906 and limb leads alone give 0.883; the best single lead is V5 (0.873) and the weakest is V2 (0.806).
