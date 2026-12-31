import io,base64,json
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('D:/Milad/Training/FLUX2/eval');N='tryon-r16-768x1024-female'
C={c['case_id']:c for c in json.loads((R/f'{N}/test-metrics/renders/protocol.json').read_text(encoding='utf-8'))['cases']}
r=lambda n,s,k:R/n/'test-metrics/renders'/(f'step{s:08d}' if s else 'base')/f'{k}.png'
W,H=204,272;K=KS;s=Image.new('RGB',(8*W,2*(H+16)),'white');d=ImageDraw.Draw(s)
for y,k in enumerate(K):
    c=C[k];cols=[('person',c['control_image_path'][0]),('garment',c['control_image_path'][1]),('base',r(N,0,k)),('female 400',r(N,400,k)),('female 800',r(N,800,k)),('L1 400',r(N+'-face-l1',400,k)),('L1 800',r(N+'-face-l1',800,k)),('TARGET',c['ground_truth'])]
    for x,(t,p) in enumerate(cols): s.paste(Image.open(p).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),(x*W,y*(H+16)+15));d.text((x*W+3,y*(H+16)+2),f'{k} {t}' if x==0 else t,fill='red')
b=io.BytesIO();s.save(b,'JPEG',quality=90);print(base64.b64encode(b.getvalue()).decode())
