import sys,re,html
s=open(sys.argv[1],encoding='utf8').read()
s=re.sub(r'<(style|script)\b.*?</\1>','',s,flags=re.S)
s=re.sub(r'</(td|th)>',' | ',s); s=re.sub(r'<(br|/p|/div|/tr|/h\d|/li|/section|/text|/figcaption|/summary)\b[^>]*>','\n',s)
s=html.unescape(re.sub(r'<[^>]+>','',s)); print('\n'.join(re.sub(r'\s+',' ',l).strip() for l in s.split('\n') if l.strip()))
