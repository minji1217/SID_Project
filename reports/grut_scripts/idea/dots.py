import re,ast
s=[l for l in open('../eb/p_ex.txt') if l.startswith('(1905231')][0]
D=ast.literal_eval(s)[-1]
