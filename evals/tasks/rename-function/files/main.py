from billing.core import calc_total
from billing.report import report

ITEMS = [(2.5, 4), (1.25, 2)]
print(calc_total(ITEMS))
print(report(ITEMS))
