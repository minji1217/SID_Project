import zipfile,re,sys
a=zipfile.ZipFile('d.pptx');b=zipfile.ZipFile('f.pptx','w',zipfile.ZIP_DEFLATED)
for i in a.infolist():
    x=a.read(i)
    m=re.fullmatch(r'ppt/slides/slide(\d+)\.xml',i.filename)
    if i.filename.startswith('ppt/theme/') or m:x=x.decode().replace('typeface="맑은 고딕"','typeface="Noto Sans KR"').encode()
    if i.filename.startswith('ppt/theme/'):x=x.decode().replace('<a:ea typeface=""/>','<a:ea typeface="Noto Sans KR"/>').encode()
    if m:
        n=str(int(m[1])-1)
        x,k=re.subn(r'<a:fld [^>]*type="slidenum"[^>]*>(.*?)</a:fld>',lambda q:'<a:r>'+re.sub(r'<a:pPr.*?(/>|</a:pPr>)','',re.sub(r'<a:t>.*?</a:t>','<a:t>'+n+'</a:t>',q[1]))+'</a:r>',x.decode(),flags=re.S)
        print(i.filename,n,k);x=x.encode()
    b.writestr(i,x)
b.close()
