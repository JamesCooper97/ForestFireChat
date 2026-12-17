import argparse, base64, glob, html, os
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cap_folder", required=True)  # predict_results\<checkpoint name>
ap.add_argument("--data_folder", default="./data/BurnScar-Change-dataset/images")
ap.add_argument("--split", default="test")
ap.add_argument("--out", default="rating_sheet.html")
a = ap.parse_args()

sample = os.path.join(a.cap_folder, "refined", "qualitative_sample.txt")
blocks = [b for b in open(sample, encoding="utf-8").read().strip().split("\n\n") if b.strip()]


def find_img(ab, stem):
    return glob.glob(os.path.join(a.data_folder, a.split, ab, stem + ".*"))[0]


def enc(img, size=320):
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


cards = []
for b in blocks:
    lines = b.split("\n")
    stem = lines[0].strip()
    cap = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}
    sup, ref, gt = cap["supervised"], cap["refined"], cap["reference"]
    added = ref[len(sup):].strip() if ref.startswith(sup) else ref
    ref_html = html.escape(sup) + (f" <b style='background:#fff3a0'>{html.escape(added)}</b>" if added and ref != sup else "")

    A = cv2.imread(find_img("A", stem))
    B = cv2.imread(find_img("B", stem))
    lab = cv2.imread(find_img("label", stem), cv2.IMREAD_GRAYSCALE)
    out = B.copy()
    cnts, _ = cv2.findContours((lab > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 255, 255), 3)

    cards.append(f"""
<div class="card" data-stem="{stem}" data-added="{html.escape(added if ref != sup else '')}">
  <h3>{stem}</h3>
  <div class="imgs">
    <figure><img src="{enc(A)}"><figcaption>Before</figcaption></figure>
    <figure><img src="{enc(B)}"><figcaption>After</figcaption></figure>
    <figure><img src="{enc(out)}"><figcaption>After + burn outline (mask)</figcaption></figure>
  </div>
  <p><b>Supervised:</b> {html.escape(sup)}</p>
  <p><b>Refined:</b> {ref_html}</p>
  <p><b>Reference:</b> {html.escape(gt)}</p>
  <label>Rating of the added detail:
    <select>
      <option value="">(not rated)</option>
      <option>Supported</option>
      <option>Unverifiable</option>
      <option>Incorrect</option>
      <option>No detail added</option>
    </select>
  </label>
</div>""")

page = """<!doctype html><meta charset="utf-8"><title>Refinement rating sheet</title>
<style>
body{font-family:sans-serif;max-width:1050px;margin:20px auto;padding:0 12px}
.card{border:1px solid #ccc;border-radius:8px;padding:10px 14px;margin:14px 0}
.imgs{display:flex;gap:8px;flex-wrap:wrap}figure{margin:0}img{width:320px;height:320px}
figcaption{font-size:12px;color:#555}p{margin:6px 0}select{font-size:14px}
textarea{width:100%;height:240px}button{font-size:15px;padding:6px 14px}
</style>
<h2>Rate the added geographic detail (bold, highlighted text)</h2>
<p>Judge only the highlighted addition. <b>Supported</b>: visible in the after image and correctly placed.
<b>Unverifiable</b>: cannot be confirmed at this resolution. <b>Incorrect</b>: contradicted by the image
(wrong feature, wrong position, or a cardinal direction). <b>No detail added</b>: caption unchanged.</p>
__CARDS__
<button onclick="summarise()">Summarise</button>
<textarea id="out" readonly></textarea>
<script>
function summarise(){
  const g={}, un=[];
  document.querySelectorAll('.card').forEach(c=>{
    const v=c.querySelector('select').value;
    if(!v){un.push(c.dataset.stem);return;}
    (g[v]=g[v]||[]).push(c.dataset.stem+': '+c.dataset.added);
  });
  let s='';
  for(const k of ['Supported','Unverifiable','Incorrect','No detail added']){
    const l=g[k]||[]; s+=k+': '+l.length+'\\n'; l.forEach(x=>s+='   '+x+'\\n');
  }
  if(un.length) s+='NOT RATED: '+un.join(', ')+'\\n';
  document.getElementById('out').value=s;
}
</script>"""
open(a.out, "w", encoding="utf-8").write(page.replace("__CARDS__", "".join(cards)))
print("wrote", a.out, "with", len(cards), "tiles")