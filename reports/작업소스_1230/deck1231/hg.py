from PIL import Image
import glob
f=sorted(glob.glob('h[0-9][0-9].png'))
for k in range(0,len(f),4):
  o=Image.new('RGB',(2210,1250),'grey')
  for i,x in enumerate(f[k:k+4]): o.paste(Image.open(x).convert('RGB').resize((1100,619)),((i%2)*1106,(i//2)*625))
  o.save(f'hg{k//4}.png')
print(len(f))
