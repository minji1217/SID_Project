import subprocess,time,sys,uno
from com.sun.star.beans import PropertyValue
src,dst=sys.argv[1:3]
p=subprocess.Popen(['soffice','--headless','--norestore','--accept=socket,host=localhost,port=2099;urp;'])
ctx=uno.getComponentContext();r=ctx.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',ctx)
for _ in range(60):
    try:c=r.resolve('uno:socket,host=localhost,port=2099;urp;StarOffice.ComponentContext');break
    except Exception:time.sleep(.5)
desk=c.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop',c)
def P(n,v):
    x=PropertyValue();x.Name=n;x.Value=v;return x
d=desk.loadComponentFromURL('file://'+src,'_blank',0,(P('Hidden',True),))
n=0
def txt(t):
    global n
    e=t.createEnumeration()
    while e.hasMoreElements():
        q=e.nextElement()
        try:q.ParaIsCharacterDistance=False;n+=1
        except Exception as ex:print('x',ex)
def shp(s):
    if s.supportsService('com.sun.star.drawing.GroupShape'):
        for i in range(s.Count):shp(s.getByIndex(i))
        return
    if s.supportsService('com.sun.star.drawing.TableShape'):
        m=s.Model
        for a in range(m.RowCount):
            for b in range(m.ColumnCount):txt(m.getCellByPosition(b,a))
        return
    if hasattr(s,'createEnumeration'):txt(s)
for i in range(d.DrawPages.Count):
    pg=d.DrawPages.getByIndex(i)
    for j in range(pg.Count):shp(pg.getByIndex(j))
print('paras',n)
opts=uno.Any('[]com.sun.star.beans.PropertyValue',(P('UseLosslessCompression',True),P('ReduceImageResolution',False),P('ExportNotes',False),P('ExportNotesPages',False)))
d.storeToURL('file://'+dst,(P('FilterName','impress_pdf_Export'),P('FilterData',opts)))
d.close(True)
try:desk.terminate()
except Exception:pass
p.wait(20)
