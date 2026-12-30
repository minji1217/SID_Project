S=${PPTX_SKILL:?pptx 스킬의 scripts 폴더 경로를 넣으세요}
node build.js && python3 $S/office/validate.py 랩미팅_코드북실험_1231.pptx
timeout 90 python3 $S/office/soffice.py --headless --convert-to pdf 랩미팅_코드북실험_1231.pptx >/dev/null
pdftoppm -jpeg -r 110 랩미팅_코드북실험_1231.pdf slide; ls slide-*.jpg | wc -l
python3 -c "
from PIL import Image
import glob
f=sorted(glob.glob('slide-*.jpg'))
for k in range(0,len(f),4):
  o=Image.new('RGB',(2210,1250),'grey')
  for i,x in enumerate(f[k:k+4]): o.paste(Image.open(x).resize((1100,619)),((i%2)*1106,(i//2)*625))
  o.save(f'g{k//4}.png')"
