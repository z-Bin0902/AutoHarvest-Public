import base64,json
from pathlib import Path
from common import OUT,load,digest

folder=OUT/'south_review'
panel=folder/'panel.json'
images={v['review_id']:base64.b64encode((folder/'blind'/(v['review_id']+'.jpg')).read_bytes()).decode() for v in load(panel)['frames']}
page=Path(__file__).with_name('visual_review_template.html').read_text()
(folder/'南区独立核准.html').write_text(page.replace('__PAYLOAD__',json.dumps({'panel_sha256':digest(panel),'images':images})),encoding='utf-8')
